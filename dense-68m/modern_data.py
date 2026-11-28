"""Small pinned batches from CPU memory maps; no full-corpus GPU allocation."""

import json

import numpy as np
import torch

from dialogue_data import ROOT
from modern_tokenizer import ModernTokenizer


class ModernCorpus:
    def __init__(self, path=ROOT / "data/dialogue-v2"):
        self.path = path
        self.report = json.loads((path / "preparation-report.json").read_text(encoding="utf-8"))
        self.tokenizer = ModernTokenizer.from_file(path / "tokenizer.json")
        self.foundation = {name: np.memmap(path / f"foundation-{name}.bin", dtype=np.uint16, mode="r")
                           for name in ("train", "validation")}
        self.sft, self.indices, self.buckets = {}, {}, {}
        for name in ("train", "validation", "curriculum"):
            self.sft[name] = np.memmap(path / f"sft-{name}.bin", dtype=np.uint16, mode="r")
            index = np.load(path / f"sft-{name}-index.npy", mmap_mode="r")
            self.indices[name] = index
            lengths = index[:, 1] - 1
            buckets = []
            previous = 0
            for length in (64, 128, 256, 512, 1024):
                choices = np.flatnonzero((lengths > previous) & (lengths <= length))
                if len(choices):
                    buckets.append((length, choices))
                previous = length
            weights = torch.tensor([len(ids) for _, ids in buckets], dtype=torch.float64)
            self.buckets[name] = buckets, weights / weights.sum()
        self.buffers = {}
        self.buffer_cursor = {}
        self.foundation_orders = {}

    def empty_batch(self, batch_size, length):
        key = batch_size, length
        if key not in self.buffers:
            self.buffers[key] = [
                (torch.empty((batch_size, length), dtype=torch.long, pin_memory=True),
                 torch.empty((batch_size, length), dtype=torch.long, pin_memory=True), torch.cuda.Event())
                for _ in range(2)]
            self.buffer_cursor[key] = 0
        index = self.buffer_cursor[key]
        self.buffer_cursor[key] = 1 - index
        inputs, targets, event = self.buffers[key][index]
        # Never overwrite pinned host memory before its previous async copy ends.
        event.synchronize()
        self.active_event = event
        return inputs, targets

    def batch(self, phase, split, batch_size, generator, context=1024, curriculum_probability=.15,
              ordinal=None, shuffle_seed=42):
        if phase == "foundation":
            tokens = self.foundation[split]
            if split == "train" and ordinal is not None:
                blocks = (len(tokens) - 1) // context
                positions = []
                for absolute in range(ordinal, ordinal + batch_size):
                    epoch, local = divmod(absolute, blocks)
                    key = epoch, context, shuffle_seed
                    if key not in self.foundation_orders:
                        order_generator = torch.Generator().manual_seed(100000 + shuffle_seed * 1000 + epoch)
                        self.foundation_orders[key] = torch.randperm(blocks, generator=order_generator).numpy()
                    positions.append(int(self.foundation_orders[key][local]) * context)
            else:
                positions = torch.randint(len(tokens) - context - 1, (batch_size,), generator=generator).tolist()
            inputs, targets = self.empty_batch(batch_size, context)
            x, y = inputs.numpy(), targets.numpy()
            for row, start in enumerate(positions):
                x[row] = tokens[start:start+context]
                y[row] = tokens[start+1:start+context+1]
        else:
            if split == "train" and torch.rand((), generator=generator).item() < curriculum_probability:
                split = "curriculum"
            groups, weights = self.buckets[split]
            choice = torch.multinomial(weights, 1, generator=generator).item()
            length, candidates = groups[choice]
            rows = torch.randint(len(candidates), (batch_size,), generator=generator).numpy()
            inputs, targets = self.empty_batch(batch_size, length)
            inputs.zero_()
            targets.fill_(-100)
            x, y = inputs.numpy(), targets.numpy()
            for row, example in enumerate(candidates[rows]):
                offset, total, loss_start = self.indices[split][example]
                sequence = self.sft[split][offset:offset+total]
                x[row, :total-1] = sequence[:-1]
                y[row, loss_start-1:total-1] = sequence[loss_start:]
        result = inputs.to("cuda", non_blocking=True), targets.to("cuda", non_blocking=True)
        self.active_event.record()
        return result
