"""Complete-conversation encoding shared by post-training and the web demo.

No vocabulary or model changes. Training rejects overlong samples rather than
silently removing a dependency, a target answer, or its end-of-turn token.
"""
import copy
import json
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset


def normalize_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty conversations list")
    result = copy.deepcopy(messages)
    for i, message in enumerate(result):
        if message.get("role") not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"Unknown message role at index {i}")
        message["content"] = message.get("content") or ""
        if not isinstance(message["content"], str):
            raise ValueError("This text training path requires string content")
        if message["role"] == "system" and i != 0:
            raise ValueError("System messages must precede the conversation")
        for field in ("tools", "tool_calls"):
            if isinstance(message.get(field), str):
                message[field] = json.loads(message[field]) if message[field] else None
    return result


def render_chat(tokenizer, messages, generation=False, thinking=False, tools=None):
    messages = normalize_messages(messages)
    if tools is None and messages[0]["role"] == "system":
        tools = messages[0].get("tools")
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=generation,
        open_thinking=thinking, tools=tools,
    )


def encode_conversation(tokenizer, messages, max_length, supervision="all", target_scope="assistant"):
    """Use rendered message spans, not role strings found inside user content."""
    messages = normalize_messages(messages)
    if target_scope not in {"assistant", "response"}:
        raise ValueError("target_scope must be assistant or response")
    if messages[-1]["role"] != "assistant":
        raise ValueError("An SFT example must end with a complete assistant answer")
    text = render_chat(tokenizer, messages)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if len(ids) > max_length:
        raise OverflowError(f"Complete dialogue has {len(ids)} tokens; limit={max_length}")
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if supervision == "last":
        assistant_indices = assistant_indices[-1:]
    elif supervision != "all":
        raise ValueError("supervision must be all or last")
    labels = [-100] * len(ids)
    header = f"{tokenizer.bos_token}assistant\n"
    for i in assistant_indices:
        if i == 0:
            raise ValueError("An assistant target needs preceding context")
        before = render_chat(tokenizer, messages[:i])
        through = render_chat(tokenizer, messages[:i + 1])
        if not through.startswith(before + header) or not text.startswith(through):
            raise ValueError("Template changes historical messages; span masking is unsupported")
        start, end = len(before + header), len(through)
        if target_scope == "response":
            # Remove only the deterministic EMPTY thought block inserted by
            # the template. Nonempty reasoning and tool-call bodies stay.
            terminal = through.rstrip("\n")
            if not terminal.endswith(tokenizer.eos_token):
                raise ValueError("Response targets require a terminal EOS")
            eos_start = len(terminal) - len(tokenizer.eos_token)
            body = through[start:eos_start]
            empty_thought = re.match(r"<think>\s*</think>\s*", body)
            if empty_thought:
                start += empty_thought.end()
            end = len(terminal)
            if start >= eos_start:
                raise ValueError("Response has no content before EOS")
        for j, (a, b) in enumerate(encoded["offset_mapping"]):
            if start <= a < b <= end:
                labels[j] = ids[j]
    if not any(x != -100 for x in labels[1:]):
        raise ValueError("Example contains no supervised next-token targets")
    return ids, labels


def build_chat_context(tokenizer, history, max_tokens, max_rounds=None,
                       system=None, thinking=False, tools=None):
    """Select complete user turns without mutating canonical history.

    A turn contains user + assistant/tool exchanges, so dropping old turns never
    leaves an orphan tool result. Never truncate the current user turn.
    """
    if max_tokens < 1:
        raise ValueError("No token budget remains for the prompt")
    messages = normalize_messages(history)
    prefix = []
    if messages[0]["role"] == "system":
        prefix, messages = messages[:1], messages[1:]
    if system is not None:
        prefix = [{"role": "system", "content": system}]
    turns = []
    for message in messages:
        if message["role"] == "user":
            turns.append([])
        if not turns:
            raise ValueError("History must start with a user turn")
        turns[-1].append(message)
    if not turns:
        raise ValueError("History has no user turn")
    original_count = len(turns)
    if max_rounds is not None:
        if max_rounds < 0:
            raise ValueError("max_rounds cannot be negative")
        turns = turns[-(max_rounds + 1):]
    while True:
        selected = prefix + [m for turn in turns for m in turn]
        prompt = render_chat(tokenizer, selected, generation=True, thinking=thinking, tools=tools)
        count = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if count <= max_tokens:
            return selected, prompt, original_count - len(turns)
        if len(turns) == 1:
            raise ValueError(f"Current turn needs {count} tokens; prompt budget={max_tokens}")
        turns = turns[1:]


class ConversationDataset(Dataset):
    """Byte-offset index: bounded RAM even for large UTF-8 JSONL datasets."""
    def __init__(self, path, tokenizer, max_length=1024, overflow="error", supervision="all", target_scope="assistant"):
        if overflow not in {"error", "skip"}:
            raise ValueError("overflow must be error or skip")
        self.path = Path(path)
        self.tokenizer, self.max_length, self.supervision = tokenizer, max_length, supervision
        self.target_scope = target_scope
        self.offsets = []
        self.stats = {"accepted": 0, "overlong": 0, "tokens": 0, "supervised_tokens": 0}
        with self.path.open("rb") as stream:
            line_number = 0
            while True:
                offset, line = stream.tell(), stream.readline()
                if not line:
                    break
                line_number += 1
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    ids, labels = encode_conversation(tokenizer, row["conversations"], max_length, supervision, target_scope)
                except OverflowError as exc:
                    self.stats["overlong"] += 1
                    if overflow == "skip":
                        continue
                    raise ValueError(f"{self.path}:{line_number}: {exc}") from exc
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{self.path}:{line_number}: {exc}") from exc
                self.offsets.append(offset)
                self.stats["accepted"] += 1
                self.stats["tokens"] += len(ids)
                self.stats["supervised_tokens"] += sum(x != -100 for x in labels[1:])
        if not self.offsets:
            raise ValueError("No usable SFT examples remain")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            messages = json.loads(stream.readline())["conversations"]
        ids, labels = encode_conversation(self.tokenizer, messages, self.max_length, self.supervision, self.target_scope)
        padding = self.max_length - len(ids)
        return (torch.tensor(ids + [self.tokenizer.pad_token_id] * padding),
                torch.tensor(labels + [-100] * padding))
