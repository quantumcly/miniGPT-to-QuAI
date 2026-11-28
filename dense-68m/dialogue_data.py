"""Character tokens, explicit roles, assistant-only labels and bounded chat history."""

import hashlib
import json
import os
import unicodedata
from pathlib import Path

import numpy as np
import torch
from opencc import OpenCC


ROOT = Path(os.environ.get("TINY_GPT_PROJECT_ROOT", Path(__file__).resolve().parent)).resolve()
SPECIAL = ["<pad>", "<bos>", "<user>", "<assistant>", "<eot>", "<unk>"]
CONVERTER = OpenCC("t2s")


def normalize(text):
    return CONVERTER.convert(unicodedata.normalize("NFKC", text.replace("\r\n", "\n"))).strip()


class DialogueTokenizer:
    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.tokens = vocabulary["tokens"]
        self.mapping = {token: index for index, token in enumerate(self.tokens)}
        if self.tokens[:len(SPECIAL)] != SPECIAL:
            raise ValueError("Unexpected special token IDs.")
        self.pad, self.bos, self.user, self.assistant, self.eot, self.unk = range(len(SPECIAL))

    def encode(self, text):
        # Literal user text never turns into role/control IDs.
        return [self.mapping.get(character, self.unk) for character in normalize(text)]

    def decode(self, ids):
        return "".join(self.tokens[index] if index >= len(SPECIAL) else
                       ("�" if index == self.unk else "") for index in ids)

    def serialize(self, messages):
        ids, supervised = [self.bos], [False]
        for index, message in enumerate(messages):
            expected = "user" if index % 2 == 0 else "assistant"
            if message["role"] != expected:
                raise ValueError("Messages must alternate user and assistant, starting with user.")
            assistant = expected == "assistant"
            content = self.encode(message["content"])
            if not content:
                raise ValueError("Empty messages are not supported.")
            ids.extend([self.assistant if assistant else self.user] + content + [self.eot])
            supervised.extend([False] + [assistant] * (len(content) + 1))
        return ids, supervised

    def prompt(self, messages, context_length, reserve_tokens=64):
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("Generation must follow a user message.")
        messages = list(messages)
        limit = context_length - reserve_tokens
        if limit < 8:
            raise ValueError("Insufficient context budget.")
        removed = 0
        while True:
            ids, _ = self.serialize(messages)
            if len(ids) + 1 <= limit:
                return ids + [self.assistant], removed
            if len(messages) == 1:
                raise ValueError(f"The current message is too long; shorten it to about {limit - 5} characters.")
            messages = messages[2:]
            removed += 1


class DialogueCorpus:
    def __init__(self, data_dir, device):
        self.path = Path(data_dir)
        self.tokenizer = DialogueTokenizer(json.loads((self.path / "vocabulary.json").read_text(encoding="utf-8")))
        self.splits = {}
        self.fingerprints = {}
        self.buckets = {}
        self.audit = {"validation_exact_reply_pairs_removed": 0}
        # Different source conversations may share a generic identical last exchange.
        # Remove those validation rows without modifying the downloaded/prepared files.
        training_pairs = set()
        validation_keep = None
        for name in ("train", "validation"):
            path = self.path / f"{name}.jsonl"
            if not path.exists():
                raise ValueError("Readable dialogue records are required for split auditing.")
            keep = []
            with path.open(encoding="utf-8") as handle:
                for i, line in enumerate(handle):
                    messages = json.loads(line)["messages"]
                    pair = hashlib.sha256((messages[-2]["content"] + "\0" + messages[-1]["content"]).encode("utf-8")).digest()
                    if name == "train":
                        training_pairs.add(pair)
                    elif pair not in training_pairs:
                        keep.append(i)
                    else:
                        self.audit["validation_exact_reply_pairs_removed"] += 1
            if name == "validation":
                validation_keep = keep
        for name in ("train", "validation"):
            with np.load(self.path / f"{name}.npz") as arrays:
                selected_ids, selected_mask = arrays["ids"], arrays["mask"]
                if name == "validation":
                    selected_ids, selected_mask = selected_ids[validation_keep], selected_mask[validation_keep]
                # Compact storage on the GPU; batch conversion to long happens after sampling.
                self.splits[name] = (
                    torch.as_tensor(selected_ids.astype(np.int32), device=device),
                    torch.as_tensor(selected_mask.astype(bool), device=device),
                )
                lengths = (selected_ids != self.tokenizer.pad).sum(axis=1) - 1
                groups = []
                previous = 0
                for size in (64, 128, 256, 512):
                    indices = np.flatnonzero((lengths > previous) & (lengths <= size))
                    if len(indices):
                        groups.append((size, torch.as_tensor(indices, dtype=torch.long, device=device)))
                    previous = size
                self.buckets[name] = (groups, torch.tensor([len(indices) for _, indices in groups],
                                                          dtype=torch.float32, device=device))
        for path in (self.path / "train.npz", self.path / "validation.npz", self.path / "vocabulary.json"):
            self.fingerprints[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    def batch(self, split, batch_size, generator, assistant_only=True, bucketed=False):
        ids, masks = self.splits[split]
        length = ids.shape[1] - 1
        if bucketed:
            groups, probabilities = self.buckets[split]
            choice = torch.multinomial(probabilities, 1, generator=generator).item()
            length, candidates = groups[choice]
            chosen = torch.randint(len(candidates), (batch_size,), generator=generator, device=ids.device)
            index = candidates[chosen]
        else:
            index = torch.randint(len(ids), (batch_size,), generator=generator, device=ids.device)
        selected = ids[index, :length + 1].long()
        inputs, targets = selected[:, :-1], selected[:, 1:].clone()
        allowed = masks[index, 1:length + 1] if assistant_only else targets != self.tokenizer.pad
        targets.masked_fill_(~allowed, -100)
        return inputs, targets
