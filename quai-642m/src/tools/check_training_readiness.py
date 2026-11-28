# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Local CUDA engineering acceptance, explicit migration, and resume checks.

This performs eight disposable optimizer updates total. It is not a capability
benchmark or a formal training run. No third-party weights are downloaded.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from pathlib import Path
import gc
import hashlib
import json
import subprocess
import sys
import time
import warnings

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import datasets
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoTokenizer
from model.model_quai import QuAIConfig, causal_gqa
from scripts.prepare_arithmetic_curriculum import prepare
from trainer.attention_upgrade import enable_headwise_gate
from trainer.chat_training import load_policy


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return set(left) == set(right) and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right


def run(cmd, output, name):
    start = time.time()
    with (output / f"{name}.log").open("w", encoding="utf-8") as stream:
        result = subprocess.run([str(x) for x in cmd], cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} failed; inspect {output / (name + '.log')}")
    print(f"PASS {name}: {time.time() - start:.2f}s", flush=True)


def probe_backends():
    results = {}
    q = torch.randn(2, 8, 128, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 4, 128, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    torch.use_deterministic_algorithms(False)
    for name, backend in [("math", SDPBackend.MATH), ("cudnn", SDPBackend.CUDNN_ATTENTION), ("flash", SDPBackend.FLASH_ATTENTION)]:
        try:
            with warnings.catch_warnings(record=True) as notes, sdpa_kernel(backend):
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                y.float().square().mean().backward()
            results[name] = {"forward_backward": True, "finite": bool(torch.isfinite(y).all()),
                             "warnings": [str(w.message) for w in notes]}
        except RuntimeError as exc:
            results[name] = {"forward_backward": False, "reason": str(exc)}
    # Cached chunks must use the lower-right mask, not SDPA's upper-left shortcut.
    for length in [1, 3]:
        query = q[:, :, :length].detach()
        reference = causal_gqa(query, k.detach(), v.detach(), backend="math")
        try:
            actual = causal_gqa(query, k.detach(), v.detach(), backend="cudnn")
            results[f"cudnn_cached_{length}"] = {"forward": True,
                "max_abs_error_vs_math": float((actual - reference).abs().max()),
                "close_to_math": bool(torch.allclose(actual, reference, atol=.03, rtol=.03))}
        except RuntimeError as exc:
            results[f"cudnn_cached_{length}"] = {"forward": False, "reason": str(exc)}
    return results


def benchmark():
    result = {}
    for length in [128, 1024]:
        q = torch.randn(2, 8, length, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(2, 4, length, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        for name in ["math", "cudnn"]:
            for _ in range(2):
                causal_gqa(q, k, v, backend=name).float().square().mean().backward()
                q.grad = k.grad = v.grad = None
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(5):
                causal_gqa(q, k, v, backend=name).float().square().mean().backward()
                q.grad = k.grad = v.grad = None
            torch.cuda.synchronize()
            result[f"{name}_T{length}"] = {"forward_backward_ms": (time.perf_counter() - start) * 1000 / 5,
                                           "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2}
    return result


def main(args):
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty readiness output folder")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    source_hash = digest(args.init)
    report = {"kind": "engineering_only", "started_epoch": time.time(), "formal_training_started": False,
              "source_weight": str(args.init.resolve()), "source_sha256": source_hash,
              "hardware": {"gpu": torch.cuda.get_device_name(0),
                           "memory_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
                           "torch": torch.__version__, "cuda": torch.version.cuda,
                           "cudnn": torch.backends.cudnn.version(),
                           "flash_compiled": torch.backends.cuda.is_flash_attention_available()}}
    tokenizer = AutoTokenizer.from_pretrained(REPO / "model", local_files_only=True)
    report["migration"] = enable_headwise_gate(args.init, tokenizer, output / "gated-init", QuAIConfig())
    write(output / "progress.json", {"stage": "migration_passed"})
    report["backends"] = probe_backends()
    assert report["backends"]["cudnn"]["forward_backward"]
    assert all(report["backends"][f"cudnn_cached_{n}"].get("close_to_math") for n in [1, 3])
    report["attention_microbenchmark"] = benchmark()
    gc.collect(); torch.cuda.empty_cache()
    protected = REPO.parent / "runs/arithmetic-gates-v1/data/final-eval.jsonl"
    holdouts = [protected] if protected.exists() else []
    report["data"] = prepare(output / "smoke-data", 16, 8, 8, 3, 42, holdouts)
    common = [sys.executable, "-X", "utf8", "-m", "trainer.train_chat", "--stage", "sft",
              "--init", output / "gated-init/model.pth", "--data", output / "smoke-data/train.jsonl",
              "--device", "cuda:0", "--precision", "bfloat16", "--max-length", "128",
              "--batch-size", "2", "--accumulation-steps", "2", "--epochs", "1",
              "--learning-rate", "1e-5", "--target-scope", "response", "--loss-audit-every", "1",
              "--save-every", "2"]
    for name, folder, steps, resume in [("continuous", "continuous", 3, False),
        ("split-two", "split", 2, False), ("split-resume", "split", 3, True)]:
        cmd = common + ["--output", output / folder, "--max-steps", str(steps),
                        "--attention-backend", "math", "--deterministic"]
        if resume:
            cmd.append("--resume")
        run(cmd, output, name)
    a = torch.load(output / "continuous/training.pt", map_location="cpu", weights_only=True, mmap=True)
    b = torch.load(output / "split/training.pt", map_location="cpu", weights_only=True, mmap=True)
    report["deterministic_resume"] = {key: equal(a[key], b[key]) for key in ["model", "optimizer", "torch_rng", "cuda_rng"]}
    report["deterministic_resume"]["position"] = all(a["progress"][k] == b["progress"][k] for k in ["step", "epoch", "cursor"])
    assert all(report["deterministic_resume"].values())
    del a, b; gc.collect()
    run(common + ["--output", output / "cudnn-smoke", "--max-steps", "2", "--attention-backend", "cudnn"], output, "cudnn-smoke")
    report["smoke_metrics"] = {}
    for name in ["continuous", "split", "cudnn-smoke"]:
        metrics = [json.loads(s) for s in (output / name / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
        report["smoke_metrics"][name] = {"updates": len(metrics), "last_loss": metrics[-1]["loss"],
            "peak_allocated_mib": max(x["cuda_peak_allocated_mib"] for x in metrics),
            "loss_audit": metrics[-1]["objective_audit"], "last_grad_norm": metrics[-1]["grad_norm"]}
    assert digest(args.init) == source_hash
    report.update(status="passed", optimizer_updates_total=8, finished_epoch=time.time(), source_unchanged=True)
    write(output / "result.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as exc:
        if args.output.exists():
            write(args.output / "failure.json", {"error": repr(exc), "epoch": time.time()})
        raise
