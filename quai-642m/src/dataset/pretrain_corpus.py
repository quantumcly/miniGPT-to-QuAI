"""Immutable raw-text token cache with lossless document-local chunking."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

INDEX_DTYPE = np.dtype([("offset", "<u8"), ("length", "<u4"), ("document", "<u4"), ("source", "<u2")])


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(text):
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def write_corpus(rows, output, tokenizer, max_length=1024, tokenizer_sha256=None, batch_size=256):
    """Tokenize every character; overlap one input token at chunk boundaries.

    A document has exactly len(BOS+text+EOS)-1 targets, each appearing once.
    No token is predicted from a different document and EOS is not invented
    at an internal chunk boundary. Only the model shifts the labels.
    """
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to overwrite an existing token cache")
    if max_length < 2 or len(tokenizer) > 65536:
        raise ValueError("Require max_length>=2 and a uint16-compatible vocabulary")
    output.mkdir(parents=True, exist_ok=True)
    index, sources, counts, tokens, targets = [], {}, Counter(), Counter(), Counter()
    offset, documents = 0, 0
    content_digest = hashlib.sha256()
    group_digest = hashlib.sha256()
    batch = []
    original_limit = tokenizer.model_max_length
    tokenizer.model_max_length = 10**12
    with (output / "tokens.bin").open("wb") as stream:
        def consume(items):
            nonlocal offset, documents
            texts = [r["text"] for r in items]
            encoded = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
            for row, body in zip(items, encoded):
                if not body:
                    raise ValueError("Document has no text tokens")
                source = row["source"]
                sid = sources.setdefault(source, len(sources))
                ids = np.asarray([tokenizer.bos_token_id] + body + [tokenizer.eos_token_id], dtype="<u2")
                stream.write(ids.tobytes())
                for start in range(0, len(ids) - 1, max_length - 1):
                    length = min(max_length, len(ids) - start)
                    index.append((offset + start, length, documents, sid))
                counts[source] += 1
                tokens[source] += len(ids)
                targets[source] += len(ids) - 1
                content_digest.update(bytes.fromhex(text_hash(row["text"])))
                group_digest.update(str(row.get("group_id", documents)).encode() + b"\n")
                offset += len(ids)
                documents += 1
            if documents % 32768 == 0:
                print(json.dumps({"preparing_documents": documents, "stored_tokens": offset}), flush=True)
        try:
            for row in rows:
                if not isinstance(row.get("text"), str) or not row["text"].strip() or not row.get("source"):
                    raise ValueError("Raw documents require nonempty text and a source")
                batch.append(row)
                if len(batch) == batch_size:
                    consume(batch); batch = []
            if batch:
                consume(batch)
        finally:
            tokenizer.model_max_length = original_limit
    if not index:
        raise ValueError("No usable raw-text documents")
    array = np.asarray(index, dtype=INDEX_DTYPE)
    np.save(output / "index.npy", array, allow_pickle=False)
    manifest = {"version": 1, "objective": "all_nonpadding_next_tokens_once_per_document",
        "max_length": max_length, "documents": documents, "chunks": len(array),
        "stored_tokens": offset, "target_tokens": int((array["length"].astype(np.uint64) - 1).sum()),
        "document_counts": dict(counts), "source_token_counts": dict(tokens), "source_target_counts": dict(targets),
        "sources": sources, "tokenizer_sha256": tokenizer_sha256,
        "content_digest": content_digest.hexdigest(), "group_digest": group_digest.hexdigest(),
        "truncated_tokens": 0, "zero_target_documents": 0,
        "files": {n: file_hash(output / n) for n in ["tokens.bin", "index.npy"]}}
    assert manifest["target_tokens"] == sum(targets.values())
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


class TokenCorpus:
    def __init__(self, path, tokenizer_sha256=None, verify=True):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        if tokenizer_sha256 is not None and self.manifest["tokenizer_sha256"] != tokenizer_sha256:
            raise ValueError("Token cache tokenizer fingerprint differs")
        if verify:
            for name, expected in self.manifest["files"].items():
                if file_hash(self.path / name) != expected:
                    raise ValueError(f"Token cache changed: {name}")
        self.index = np.load(self.path / "index.npy", mmap_mode="r", allow_pickle=False)
        self.tokens = np.memmap(self.path / "tokens.bin", dtype="<u2", mode="r")
        if self.index.dtype != INDEX_DTYPE or len(self.index) != self.manifest["chunks"]:
            raise ValueError("Token cache index schema/count differs")
        if np.any(self.index["length"] < 2) or np.any(self.index["length"] > self.manifest["max_length"]):
            raise ValueError("Invalid chunk lengths")
        if np.any(self.index["offset"] + self.index["length"] > len(self.tokens)):
            raise ValueError("Chunk outside token storage")

    def __len__(self):
        return len(self.index)

    def close(self):
        for value in (self.tokens, self.index):
            if getattr(value, "_mmap", None) is not None:
                value._mmap.close()

    def __getitem__(self, index):
        row = self.index[index]
        start, length = int(row["offset"]), int(row["length"])
        ids = torch.from_numpy(self.tokens[start:start + length].astype(np.int64))
        labels = ids.clone()
        labels[0] = -100
        return ids, labels

    def batch(self, indices, pad_id):
        rows = [self[int(i)] for i in indices]
        length = max(len(x) for x, _ in rows)
        ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        for i, (x, y) in enumerate(rows):
            ids[i, :len(x)], labels[i, :len(y)] = x, y
        return ids, labels

    def order(self, seed, epoch, bucket_size=512):
        order = np.random.default_rng(seed + epoch).permutation(len(self))
        # Local length sorting reduces padding without concatenating documents.
        if bucket_size:
            for start in range(0, len(order), bucket_size):
                part = order[start:start + bucket_size]
                order[start:start + bucket_size] = part[np.argsort(self.index["length"][part], kind="stable")]
        return order
