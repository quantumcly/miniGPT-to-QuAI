"""Load the existing chapter splits and draw aligned next-character windows."""

import hashlib
import json
from pathlib import Path

import torch


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "sanguo"


def encode(text, vocabulary):
    unknown = sorted(set(text) - set(vocabulary["char_to_id"]))
    if unknown:
        raise ValueError("Characters outside the fixed vocabulary: " + repr("".join(unknown)))
    return [vocabulary["char_to_id"][character] for character in text]


def decode(token_ids, vocabulary):
    return "".join(vocabulary["id_to_char"][int(index)] for index in token_ids)


class Corpus:
    def __init__(self, data_dir=DEFAULT_DATA_DIR, device="cpu"):
        self.data_dir = Path(data_dir).resolve()
        self.vocabulary = json.loads((self.data_dir / "vocab.json").read_text(encoding="utf-8"))
        characters = self.vocabulary["id_to_char"]
        if len(characters) != self.vocabulary["vocab_size"] or len(set(characters)) != len(characters):
            raise ValueError("Invalid vocabulary inventory.")
        if self.vocabulary["char_to_id"] != {character: index for index, character in enumerate(characters)}:
            raise ValueError("Vocabulary maps are inconsistent.")
        self.fingerprints = {}
        self.splits = {}
        for split, filename in (("train", "train.txt"), ("validation", "validation.txt")):
            raw = (self.data_dir / filename).read_bytes()
            self.fingerprints[split] = hashlib.sha256(raw).hexdigest()
            self.splits[split] = torch.tensor(encode(raw.decode("utf-8"), self.vocabulary),
                                              dtype=torch.long, device=device)
        self.fingerprints["vocabulary"] = hashlib.sha256(
            (self.data_dir / "vocab.json").read_bytes()).hexdigest()
        self.segment_lengths = None
        self._valid_starts = {}
        segment_path = self.data_dir / "segments.json"
        if segment_path.exists():
            segment_bytes = segment_path.read_bytes()
            self.segment_lengths = json.loads(segment_bytes)
            self.fingerprints["segments"] = hashlib.sha256(segment_bytes).hexdigest()
            for split, data in self.splits.items():
                lengths = self.segment_lengths[split]
                if not lengths or any(length < 1 for length in lengths) or sum(lengths) != len(data):
                    raise ValueError("Sampling segment lengths do not match the split.")

    def batch(self, split, batch_size, context_length, generator):
        data = self.splits[split]
        if len(data) <= context_length:
            raise ValueError("A split must contain at least context_length + 1 characters.")
        if self.segment_lengths is None or len(self.segment_lengths[split]) == 1:
            starts = torch.randint(len(data) - context_length, (batch_size, 1),
                                   device=data.device, generator=generator)
        else:
            key = (split, context_length)
            if key not in self._valid_starts:
                ranges, offset = [], 0
                for length in self.segment_lengths[split]:
                    if length > context_length:
                        ranges.append(torch.arange(offset, offset + length - context_length, device=data.device))
                    offset += length
                if not ranges:
                    raise ValueError("No segment is long enough for this context.")
                self._valid_starts[key] = torch.cat(ranges)
            valid = self._valid_starts[key]
            choices = torch.randint(len(valid), (batch_size, 1), device=data.device, generator=generator)
            starts = valid[choices]
        positions = starts + torch.arange(context_length, device=data.device)
        return data[positions], data[positions + 1]
