"""Actual 64M CUDA pretraining recovery checks and measured throughput."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import datasets
import numpy as np
import torch
from transformers import AutoTokenizer
from dataset.pretrain_corpus import TokenCorpus, write_corpus
from trainer.chat_training import load_policy, tokenizer_fingerprint
from trainer.pretrain_engine import atomic_json


def equal(a, b):
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict): return set(a) == set(b) and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)): return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def main(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)
    fp = tokenizer_fingerprint(tokenizer)
    write_corpus([{"text": "这是一条原始文本工程样本。" * 3 + str(i), "source": "fixture"} for i in range(32)],
                 out / "train", tokenizer, 64, fp)
    write_corpus([{"text": "独立的原始文本验证。", "source": "validation"}], out / "validation", tokenizer, 64, fp)
    common = [sys.executable, "-X", "utf8", "-u", "-m", "trainer.train_pretrain", "--init", str(args.init),
              "--corpus", str(out / "train"), "--validation-corpus", str(out / "validation"),
              "--device", "cuda:0", "--precision", "bfloat16", "--batch-size", "2", "--accumulation-steps", "2",
              "--epochs", "1", "--audit-every", "1", "--save-every", "2", "--log-every", "1"]
    for name, folder, count, resume, backend in [("continuous", "continuous", 3, False, "math"),
        ("split-two", "split", 2, False, "math"), ("split-resume", "split", 3, True, "math"),
        ("fa4-smoke", "fa4-smoke", 2, False, "fa4")]:
        cmd = common + ["--output", str(out / folder), "--max-updates", str(count), "--attention-backend", backend]
        if backend == "math": cmd.append("--deterministic")
        if resume: cmd.append("--resume")
        with (out / f"{name}.log").open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode: raise RuntimeError(f"CUDA acceptance {name} failed")
        print(f"PASS {name}", flush=True)
    a = torch.load(out / "continuous/training.pt", map_location="cpu", weights_only=True)
    b = torch.load(out / "split/training.pt", map_location="cpu", weights_only=True)
    keys = ["model", "optimizer", "scaler", "torch_rng", "cuda_rng", "python_rng", "numpy_rng", "visited", "epoch", "cursor", "step", "tokens_seen", "coverage"]
    comparisons = {k: equal(a[k], b[k]) for k in keys}
    assert all(comparisons.values()), comparisons
    assert all(x["exp_avg"].dtype == torch.float32 and x["exp_avg_sq"].dtype == torch.float32 for x in a["optimizer"]["state"].values())
    del a, b; gc.collect()
    atomic_json(out / "resume-comparison.json", comparisons)
    corpus = TokenCorpus(args.corpus, fp)
    order = corpus.order(42, 0, 512)
    positions = np.linspace(0, len(order) - args.batch_size, 24, dtype=np.int64)
    batches = [corpus.batch(order[p:p + args.batch_size], tokenizer.pad_token_id) for p in positions]
    model, _ = load_policy(args.init, tokenizer)
    model.to("cuda").train(); torch.use_deterministic_algorithms(False)
    moments = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
    benchmark = {}
    for backend in ["cudnn", "fa4"]:
        for layer in model.model.layers: layer.self_attn.backend = backend
        measured_tokens, seconds = 0, 0.
        torch.cuda.reset_peak_memory_stats()
        for i, (ids, labels) in enumerate(batches[:2] + batches):
            torch.cuda.synchronize(); tick = time.perf_counter()
            ids, labels = ids.cuda(), labels.cuda()
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16): result = model(ids, labels=labels)
            result.loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tick
            assert bool(torch.isfinite(result.loss)) and bool(torch.isfinite(grad))
            if i >= 2:
                measured_tokens += int((labels[:, 1:] != -100).sum()); seconds += elapsed
        benchmark[backend] = {"batch_size": args.batch_size, "batches": len(batches), "seconds": seconds,
            "target_tokens": measured_tokens, "target_tokens_per_second": measured_tokens / seconds,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2}
    best = max(benchmark, key=lambda k: benchmark[k]["target_tokens_per_second"])
    compute_seconds = corpus.manifest["target_tokens"] / benchmark[best]["target_tokens_per_second"]
    result = {"status": "passed", "resume_exact": comparisons, "optimizer_fp32": True,
        "disposable_optimizer_updates": 8, "benchmark": benchmark, "selected_backend": best,
        "selected_batch_size": args.batch_size, "accumulation_steps": 32,
        "estimated_compute_seconds": compute_seconds, "estimated_total_hours_range": [compute_seconds / 3600, compute_seconds * 1.5 / 3600],
        "training_tokens": corpus.manifest["target_tokens"], "training_chunks": len(corpus),
        "estimated_optimizer_updates": int(np.ceil(len(corpus) / (args.batch_size * 32))),
        "estimate_is_not_a_deadline": True, "original_weights_changed": False}
    atomic_json(out / "result.json", result)
    corpus.close()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    try: main(args)
    except Exception as exc:
        if args.output.exists(): atomic_json(args.output / "failure.json", {"error": repr(exc), "epoch": time.time()})
        raise
