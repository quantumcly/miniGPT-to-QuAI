# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Compare old code numerics and check a full 1024-token CUDA backward pass.

No optimizer updates or capability evaluation are performed.
"""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import datasets
import torch
from transformers import AutoTokenizer
from model.model_quai import QuAIConfig
from trainer.chat_training import load_policy


def main(args):
    if args.output.exists():
        raise ValueError("Refusing to overwrite compatibility evidence")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "model", local_files_only=True)
    model, _ = load_policy(args.init, tokenizer, QuAIConfig())
    model.eval()
    spec = importlib.util.spec_from_file_location("legacy_quai_reference", args.legacy_repo / "model/model_quai.py")
    legacy_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy_module)
    legacy = legacy_module.QuAIForCausalLM(legacy_module.QuAIConfig(**model.config.to_dict())).eval()
    legacy.load_state_dict(model.state_dict(), strict=True)
    ids = torch.randint(3, len(tokenizer), (1, 12))
    reference = {}
    with torch.no_grad():
        for name in ["eager", "math"]:
            for layer in legacy.model.layers:
                layer.self_attn.flash = name == "math"
            for layer in model.model.layers:
                layer.self_attn.backend = name
            old, new = legacy(ids).logits, model(ids).logits
            reference[name] = {"strict_old_weights": True, "bit_equal": torch.equal(old, new),
                               "max_abs_error": float((old - new).abs().max()),
                               "allclose_1e_4": torch.allclose(old, new, atol=1e-4, rtol=1e-4)}
            assert reference[name]["allclose_1e_4"], reference[name]
    del legacy, model
    gc.collect()
    model, _ = load_policy(args.gated_init, tokenizer)
    model.to("cuda").train()
    torch.use_deterministic_algorithms(False)
    ids = torch.randint(3, len(tokenizer), (2, 1024), device="cuda")
    # Reserve the same two FP32 moment arrays AdamW allocates after its first
    # update, without changing weights or inventing a resume optimizer state.
    moments = [torch.zeros_like(p) for p in model.parameters() for _ in range(2)]
    cuda = {}
    for name in args.backends:
        for layer in model.model.layers:
            layer.self_attn.backend = name
        durations = []
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(ids, labels=ids)
            result.loss.backward()
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - started)
            assert torch.isfinite(result.loss)
            assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        cuda[name] = {"batch_size": 2, "sequence_length": 1024, "bf16_forward": True,
                      "fp32_loss": float(result.loss.detach()), "finite_all_gradients": True,
                      "mean_warm_forward_backward_seconds": sum(durations[1:]) / 2,
                      "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2}
    report = {"status": "passed", "legacy_numerical_comparison": reference,
              "full_model_cuda": cuda, "optimizer_updates": 0,
              "optimizer_memory_reserve": "Two FP32 moment buffers per parameter, no optimizer.step or resume state",
              "optimizer_moment_mib": sum(x.numel() * x.element_size() for x in moments) / 1024**2,
              "formal_training_started": False}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--gated-init", type=Path, required=True)
    parser.add_argument("--legacy-repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backends", nargs="+", choices=["math", "cudnn", "fa4"], default=["math", "cudnn"])
    main(parser.parse_args())
