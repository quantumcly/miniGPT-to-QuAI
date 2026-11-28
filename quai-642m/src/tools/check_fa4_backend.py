# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Compile the optional official CuTe FA4 backend and verify outputs/gradients.

No optimizer updates, model downloads, or PyTorch replacement are performed.
Run with the isolated FA4 Python environment and a fresh output directory.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] = "1"
    os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"] = str(output / "jit-cache")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import datasets
    import torch
    from importlib.metadata import version
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model.model_quai import causal_gqa
    write(output / "progress.json", {"stage": "importing_fa4"})
    from flash_attn.cute import flash_attn_func
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    report = {"kind": "third_party_fa4_jit", "optimizer_updates": 0,
              "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
              "fa4": version("flash-attn-4"), "cutlass_dsl": version("nvidia-cutlass-dsl"),
              "torch_builtin_flash_compiled": torch.backends.cuda.is_flash_attention_available(),
              "checks": [], "benchmarks": {}}
    for length in [128, 1024]:
        write(output / "progress.json", {"stage": "jit_forward_backward", "sequence_length": length})
        # Use our real head counts/dimension, rather than a server GPU shape.
        q = torch.randn(2, 8, length, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(2, 4, length, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)

        def fa4():
            result = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True)
            result = result[0] if isinstance(result, tuple) else result
            return result.transpose(1, 2)

        started = time.perf_counter()
        actual = fa4()
        dy = torch.randn_like(actual)
        grads = torch.autograd.grad(actual, (q, k, v), dy)
        torch.cuda.synchronize()
        compile_seconds = time.perf_counter() - started
        fp32 = [t.detach().float().requires_grad_(True) for t in (q, k, v)]
        reference = causal_gqa(*fp32, backend="math")
        gold_grad = torch.autograd.grad(reference, fp32, dy.float())
        row = {"sequence_length": length, "first_forward_backward_seconds_including_jit": compile_seconds,
               "max_output_error": float((actual.float() - reference).abs().max()),
               "output_close": bool(torch.allclose(actual.float(), reference, atol=.03, rtol=.03)),
               "gradient_relative_rms_errors": [float((a.float() - b).norm() / b.norm()) for a, b in zip(grads, gold_grad)],
               "all_gradients_finite": all(bool(torch.isfinite(t).all()) for t in grads)}
        report["checks"].append(row)
        write(output / "partial.json", report)
        assert row["output_close"] and row["all_gradients_finite"]
        assert max(row["gradient_relative_rms_errors"]) < .04
        for name, function in [("fa4", fa4), ("cudnn", lambda: causal_gqa(q, k, v, backend="cudnn"))]:
            for _ in range(2):
                torch.autograd.grad(function(), (q, k, v), dy)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            for _ in range(7):
                torch.autograd.grad(function(), (q, k, v), dy)
            torch.cuda.synchronize()
            report["benchmarks"][f"{name}_T{length}"] = {
                "forward_backward_ms": (time.perf_counter() - started) * 1000 / 7,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2}
        for query_length in [1, 3]:
            short_q = q[:, :, -query_length:].detach()
            out = flash_attn_func(short_q.transpose(1, 2), k.detach().transpose(1, 2),
                                 v.detach().transpose(1, 2), causal=True)
            out = (out[0] if isinstance(out, tuple) else out).transpose(1, 2)
            gold = causal_gqa(short_q.float(), k.detach().float(), v.detach().float(), backend="math")
            assert torch.allclose(out.float(), gold, atol=.03, rtol=.03)
        report["checks"][-1]["cached_decode_q1_q3"] = True
        write(output / "partial.json", report)
    report["status"] = "passed"
    write(output / "result.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args.output.resolve())
    except Exception as exc:
        if args.output.exists():
            write(args.output / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc()})
        raise
