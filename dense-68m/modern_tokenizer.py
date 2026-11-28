"""A BPE tokenizer fitted locally on our training text, never downloaded."""

import json
import re
from pathlib import Path

from tokenizers import Tokenizer

from dialogue_data import SPECIAL, normalize


class ModernTokenizer:
    def __init__(self, tokenizer_json):
        self.json = tokenizer_json
        self.engine = Tokenizer.from_str(tokenizer_json)
        self.pad, self.bos, self.user, self.assistant, self.eot, self.unk = range(len(SPECIAL))
        if [self.engine.token_to_id(item) for item in SPECIAL] != list(range(len(SPECIAL))):
            raise ValueError("Unexpected special token IDs.")
        self.special_pattern = re.compile("(" + "|".join(re.escape(item) for item in SPECIAL) + ")")

    @classmethod
    def from_file(cls, path):
        return cls(Path(path).read_text(encoding="utf-8"))

    def encode(self, text):
        text = normalize(text)
        result = []
        for part in self.special_pattern.split(text):
            if part in SPECIAL:
                for character in part:
                    result.extend(self.engine.encode(character, add_special_tokens=False).ids)
            elif part:
                result.extend(self.engine.encode(part, add_special_tokens=False).ids)
        return result

    def decode(self, ids):
        return self.engine.decode([int(item) for item in ids], skip_special_tokens=True)

    def serialize(self, messages):
        ids, mask = [self.bos], [False]
        for i, message in enumerate(messages):
            assistant = i % 2 == 1
            if message["role"] != ("assistant" if assistant else "user"):
                raise ValueError("Messages must alternate user and assistant.")
            content = self.encode(message["content"])
            if not content:
                raise ValueError("Empty message.")
            ids.extend([self.assistant if assistant else self.user] + content + [self.eot])
            mask.extend([False] + [assistant] * (len(content) + 1))
        return ids, mask

    def prompt(self, messages, context_length, reserve_tokens=128):
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("The final message must come from the user.")
        removed, messages = 0, list(messages)
        while True:
            ids, _ = self.serialize(messages)
            if len(ids) + 1 <= context_length - reserve_tokens:
                return ids + [self.assistant], removed
            if len(messages) <= 1:
                raise ValueError("The current question is too long. Please shorten it.")
            messages = messages[2:]
            removed += 1
