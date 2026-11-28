"""Freeze a complete mini continuation corpus plus verified additive examples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("RAYON_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import datasets
import numpy as np
from transformers import AutoTokenizer
from dataset.pretrain_corpus import write_corpus, text_hash, file_hash
from scripts.prepare_arithmetic_curriculum import family, fingerprint
from trainer.chat_training import tokenizer_fingerprint


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def worked_example(a, b, op, style=0):
    answer = a + b if op == "+" else a - b
    if a < 0 or b < 0 or answer < 0:
        raise ValueError("This course uses nonnegative arithmetic")
    steps, digits, carry = [], [], 0
    for place in range(max(len(str(a)), len(str(b)))):
        x, y = a // 10**place % 10, b // 10**place % 10
        if op == "+":
            value = x + y + carry
            next_carry, digit = divmod(value, 10)
            steps.append(f"第{place + 1}位：{x}+{y}+进位{carry}={value}，写{digit}，向高位进{next_carry}。")
        else:
            value = x - y - carry
            next_carry = int(value < 0)
            digit = value + 10 * next_carry
            steps.append(f"第{place + 1}位：{x}-{y}-借位{carry}={value}，补十{10 * next_carry}后写{digit}，向高位借{next_carry}。")
        digits.append(digit); carry = next_carry
    if op == "+" and carry:
        digits.append(carry)
    assert sum(d * 10**i for i, d in enumerate(digits)) == answer
    assert op == "+" or carry == 0
    question = (f"计算{a}{op}{b}。" if style == 0 else
                f"{a}{'加上' if op == '+' else '减去'}{b}的结果是多少？")
    return question + "从个位起按十进制逐位计算。" + "".join(steps) + f"因此{a}{op}{b}={answer}。"


def split_for(a, b, op):
    value = int(fingerprint(family(a, b, op))[:8], 16) % 100
    return "train" if value < 90 else "development" if value < 95 else "final"


def arithmetic_rows(count, split, seed, protected):
    rng = random.Random(seed)
    for i in range(count):
        low, high = (10, 99) if i % 2 == 0 else (100, 999)
        while True:
            a, b, op = rng.randint(low, high), rng.randint(low, high), rng.choice(["+", "-"])
            if op == "-" and a < b:
                a, b = b, a
            group = fingerprint(family(a, b, op))
            if group not in protected and split_for(a, b, op) == split:
                break
        # Style is independent of digit length; the previous shared i%2 taught
        # an accidental two-digit/equation vs three-digit/wording shortcut.
        style = rng.randrange(2)
        yield {"text": worked_example(a, b, op, style), "source": f"program_arithmetic_{len(str(a))}digit",
               "group_id": group, "a": a, "b": b, "op": op, "answer": a + b if op == "+" else a - b}


def prepare(args):
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose an empty preparation directory")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)
    fp = tokenizer_fingerprint(tokenizer)
    previous = json.loads(args.previous_split.read_text(encoding="utf-8-sig"))
    excluded = set(map(int, np.load(args.excluded_indices, allow_pickle=False)))
    validation = list(read_rows(args.validation))
    forbidden = {text_hash(r["text"]) for r in validation}
    mini_hashes = set()
    source_digest = hashlib.sha256()
    protected = set()
    for path in args.protect_facts:
        for row in read_rows(path):
            if "group_id" in row:
                protected.add(row["group_id"])
            elif "a" in row and "b" in row:
                protected.add(fingerprint(family(row["a"], row["b"], row.get("op", row.get("operator")))))
            else:
                raise ValueError("Protected facts need a fact-family id or operands")
    stats = {"natural_source_records": 0, "excluded_by_original_index": 0,
             "extra_validation_exact_overlap": 0, "reviewed_added": 0}
    arithmetic_unique = set()

    def training_rows():
        with args.source.open("rb") as f:
            for i, raw in enumerate(f):
                source_digest.update(raw)
                row = json.loads(raw)
                text = row["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Invalid original document {i}")
                key = text_hash(text)
                mini_hashes.add(key)
                stats["natural_source_records"] += 1
                if i in excluded:
                    stats["excluded_by_original_index"] += 1
                    continue
                if key in forbidden:
                    stats["extra_validation_exact_overlap"] += 1
                    continue
                yield {"text": text, "source": "original_mini_natural", "group_id": key}
        if source_digest.hexdigest() != previous["source_sha256"]:
            raise ValueError("Original mini source differs from the previously frozen corpus")
        for path in args.reviewed:
            for row in read_rows(path):
                names = {"system": "系统", "user": "用户", "assistant": "助手", "tool": "工具"}
                parts = []
                for message in row["conversations"]:
                    if message.get("reasoning_content"):
                        parts.append("推导：" + message["reasoning_content"])
                    parts.append(names[message["role"]] + "：" + (message.get("content") or ""))
                text = "\n".join(parts)
                if text_hash(text) in forbidden:
                    raise ValueError("Reviewed supplement overlaps the natural development set")
                mini_hashes.add(text_hash(text))
                stats["reviewed_added"] += 1
                yield {"text": text, "source": "reviewed_hf_additive", "group_id": row.get("id", text_hash(text))}
        for row in arithmetic_rows(args.arithmetic_documents, "train", args.seed, protected):
            arithmetic_unique.add((row["a"], row["b"], row["op"]))
            mini_hashes.add(text_hash(row["text"]))
            yield row

    train = write_corpus(training_rows(), out / "train", tokenizer, args.max_length, fp)
    expected_natural = previous["training_records"] - stats["extra_validation_exact_overlap"]
    assert train["document_counts"]["original_mini_natural"] == expected_natural
    dev_rows = [{"text": r["text"], "source": "original_natural_validation"} for r in validation]
    dev_rows += list(arithmetic_rows(128, "development", args.seed + 1, protected))
    assert all(text_hash(r["text"]) not in mini_hashes for r in dev_rows[ len(validation): ])
    forbidden.update(text_hash(r["text"]) for r in dev_rows)
    development = write_corpus(dev_rows, out / "development", tokenizer, args.max_length, fp)

    # New final documents are outside the complete original mini file by exact
    # normalized text. This is not a claim of semantic near-duplicate removal.
    rng = random.Random(args.seed + 2)
    final_rows, eligible, seen = [], 0, set()
    scanned = 0
    for row in read_rows(args.final_source):
        scanned += 1
        key = text_hash(row["text"])
        if key in mini_hashes or key in forbidden or key in seen:
            continue
        seen.add(key); eligible += 1
        item = {"text": row["text"], "source": "new_natural_final", "group_id": key}
        if len(final_rows) < 512:
            final_rows.append(item)
        else:
            j = rng.randrange(eligible)
            if j < 512:
                final_rows[j] = item
        if eligible >= 20000:
            break
    if len(final_rows) != 512:
        raise ValueError("Not enough distinct final documents")
    final = write_corpus(final_rows, out / "final", tokenizer, args.max_length, fp)
    held = list(arithmetic_rows(64, "final", args.seed + 3, protected))
    final_groups = {r["group_id"] for r in held}
    assert len(final_groups) >= 60
    generation = []
    for i, row in enumerate(held):
        a, b, op = row["a"], row["b"], row["op"]
        for style in ["equation", "wording"]:
            prompt = f"计算：{a}{op}{b}=" if style == "equation" else f"{a}{'加上' if op == '+' else '减去'}{b}，结果是"
            generation.append({"id": f"math-{i:03d}-{style}", "prompt": prompt, "answer": row["answer"],
                               "section": f"{len(str(a))}digit_{style}", "group_id": row["group_id"]})
    for i, prefix in enumerate(["春天来了，", "中国的首都是", "把水烧开以后，", "如果食物已经发霉，", "图书馆里，", "学习数学需要"]):
        generation.append({"id": f"continuation-{i}", "prompt": prefix, "section": "free_continuation"})
    (out / "final-generation.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in generation), encoding="utf-8")
    result = {"status": "ready", "created_epoch": time.time(), "seconds": time.time() - started,
              "train": train, "development": development, "final": final, "stats": stats,
              "arithmetic_unique_equations": len(arithmetic_unique), "arithmetic_presentations": args.arithmetic_documents,
              "protected_fact_families": len(protected), "final_candidate_records_scanned": scanned,
              "final_sampling_pool_distinct_documents": eligible,
              "final_generation_cases": len(generation), "original_files_modified": False,
              "limitation": "Exact document/fact-family isolation only. Natural text and old weights may contain related arithmetic; no universal zero-contamination claim.",
              "sources": {str(p): file_hash(p) for p in [args.source, args.previous_split, args.excluded_indices, args.validation, *args.reviewed, *args.protect_facts]},
              "final_generation_sha256": file_hash(out / "final-generation.jsonl")}
    (out / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ready", "train_targets": train["target_tokens"], "train_documents": train["documents"], "seconds": result["seconds"]}), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--previous-split", type=Path, required=True)
    p.add_argument("--excluded-indices", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--final-source", type=Path, required=True)
    p.add_argument("--reviewed", type=Path, action="append", default=[])
    p.add_argument("--protect-facts", type=Path, action="append", default=[])
    p.add_argument("--arithmetic-documents", type=int, default=100000)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    prepare(p.parse_args())
