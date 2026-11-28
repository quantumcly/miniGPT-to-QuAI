"""Time-bounded local pretraining/SFT with full resumable checkpoints."""

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

project_root_hint = Path(os.environ.get("TINY_GPT_PROJECT_ROOT", Path(__file__).resolve().parent))
compile_temp = project_root_hint / "setup/compile-tmp"
compile_temp.mkdir(parents=True, exist_ok=True)
for key in ("TMP", "TEMP", "TMPDIR"):
    os.environ[key] = str(compile_temp)
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(project_root_hint / "setup/inductor-cache")
os.environ["TRITON_CACHE_DIR"] = str(project_root_hint / "setup/triton-cache")
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
os.environ["TORCHINDUCTOR_WORKER_START_METHOD"] = "spawn"

import torch

from checkpoint import atomic_save, capture_rng, restore_rng
from dialogue_data import ROOT
from model import require_cuda
from modern_data import ModernCorpus
from modern_model import ModernConfig, ModernGPT
from train import keep_awake


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def optimizer_for(model, learning_rate):
    return torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": .1},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.}],
        lr=learning_rate, betas=(.9, .95), fused=True)


@torch.inference_mode()
def evaluate(model, corpus, batches=8):
    model.eval()
    generator = torch.Generator().manual_seed(20261025)
    metrics = {}
    for phase in ("foundation", "sft"):
        total = torch.zeros((), device="cuda")
        count = torch.zeros((), device="cuda")
        for _ in range(batches):
            inputs, targets = corpus.batch(phase, "validation", 4, generator)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(inputs, targets, selected_loss=phase == "sft")
            number = (targets != -100).sum()
            total += loss * number
            count += number
        metrics[f"{phase}_validation_loss"] = (total / count).item()
    model.train()
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=["foundation", "sft"], required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile-foundation", action="store_true")
    args = parser.parse_args()
    device = require_cuda()
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required; there is no CPU fallback.")
    if args.seconds <= 0 or args.batch_size < 1 or args.eval_interval < 1 or (args.resume and args.initialize_from):
        raise ValueError("Invalid training arguments.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if (args.run_dir / "metrics.csv").exists() and not args.resume:
        raise ValueError("Run already contains training state.")
    corpus = ModernCorpus()
    torch.manual_seed(args.seed)
    settings = {"phase": args.phase, "budget_seconds": args.seconds,
                "compile_forward": args.compile_foundation and args.phase == "foundation",
                "batch_size": args.batch_size, "seed": args.seed,
                "learning_rate": 6e-4 if args.phase == "foundation" else 1.5e-4,
                "minimum_learning_rate": 6e-5 if args.phase == "foundation" else 1.5e-5,
                "warmup_steps": 300, "evaluation_interval": args.eval_interval,
                "curriculum_batch_probability": .15 if args.phase == "sft" else 0.,
                "foundation_sampling": "shuffled_fixed_blocks_without_replacement",
                "precision": "BF16_autocast_FP32_weights_and_optimizer"}
    source = None
    source_hash = None
    if args.initialize_from or args.resume:
        path = args.resume or args.initialize_from
        with path.open("rb") as handle:
            source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        source = torch.load(path, map_location="cpu", weights_only=True)
        if source.get("task") != "modern_dialogue" or source["data_fingerprints"] != corpus.report["fingerprints"]:
            raise ValueError("Only our matching local checkpoints can be loaded.")
        config = ModernConfig(**source["model_config"])
        if args.resume:
            settings = source["training_config"]
            if settings["phase"] != args.phase:
                raise ValueError("Resume must preserve the training phase.")
    else:
        if args.phase != "foundation":
            raise ValueError("SFT needs our own foundation checkpoint.")
        config = ModernConfig(vocab_size=corpus.tokenizer.engine.get_vocab_size())
    model = ModernGPT(config).to(device).train()
    if source:
        model.load_state_dict(source["model_state"], strict=True)
    optimizer = optimizer_for(model, settings["learning_rate"])
    generator = torch.Generator().manual_seed(settings["seed"] + 1)
    step, previous_elapsed, scored_tokens, context_positions = 0, 0., 0, 0
    best, best_step = float("inf"), 0
    if args.resume:
        optimizer.load_state_dict(source["optimizer_state"])
        restore_rng(source["rng_state"], generator)
        step, previous_elapsed = source["step"], source["elapsed_seconds"]
        scored_tokens, context_positions = source["scored_tokens"], source["context_positions"]
        best, best_step = source["best_validation_loss"], source["best_step"]
    origin = source["origin"] if source else {"kind": "random_weights", "seed": args.seed,
                                              "pretrained_weights_downloaded": False}
    metadata = {"format_version": 2, "task": "modern_dialogue", "model_config": config.to_dict(),
                "training_config": settings, "parameters": sum(p.numel() for p in model.parameters()),
                "tokenizer_json": corpus.tokenizer.json, "origin": origin,
                "data_fingerprints": corpus.report["fingerprints"], "gpu": torch.cuda.get_device_name(),
                "initialize_from": str(args.initialize_from.resolve()) if args.initialize_from else
                                   source.get("initialize_from") if source else None,
                "parent_checkpoint_sha256": source_hash if args.initialize_from else
                                            source.get("parent_checkpoint_sha256") if source else None}
    del source
    write_json(args.run_dir / "config.json", {k: v for k, v in metadata.items() if k != "tokenizer_json"})
    started = time.monotonic()
    stage_started_epoch = time.time()
    deadline = min(args.deadline or float("inf"), stage_started_epoch + max(0., settings["budget_seconds"] - previous_elapsed))
    torch.cuda.reset_peak_memory_stats()
    print(f"GPU: {metadata['gpu']} | {metadata['parameters']:,} parameters | {args.phase} | deadline epoch {deadline}", flush=True)
    metrics_path = args.run_dir / "metrics.csv"
    if args.resume and metrics_path.exists():
        with metrics_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if rows and int(rows[-1]["step"]) > step:
            raise ValueError("Metrics are newer than the resume checkpoint.")

    def elapsed():
        return previous_elapsed + time.monotonic() - started

    def record(final=False):
        nonlocal best, best_step
        values = evaluate(model, corpus)
        if not all(math.isfinite(value) for value in values.values()):
            raise RuntimeError("Non-finite validation loss.")
        current = values[f"{args.phase}_validation_loss"]
        improved = current < best
        if improved:
            best, best_step = current, step
        row = {"step": step, **values, "elapsed_seconds": elapsed(),
               "learning_rate": optimizer.param_groups[0]["lr"],
               "scored_tokens": scored_tokens, "context_positions": context_positions}
        exists = metrics_path.exists()
        with metrics_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        compact = {**metadata, "step": step, "model_state": model.state_dict(),
                   "best_step": best_step, "best_validation_loss": best,
                   "scored_tokens": scored_tokens, "context_positions": context_positions,
                   "elapsed_seconds": elapsed(), "evaluation": values}
        if step == 0:
            atomic_save(compact, args.run_dir / "initial.pt")
        if improved:
            atomic_save(compact, args.run_dir / "best.pt")
        atomic_save({**compact, "optimizer_state": optimizer.state_dict(),
                     "rng_state": capture_rng(generator)}, args.run_dir / "latest.pt")
        progress = {**row, "status": "complete" if final else "training", "phase": args.phase,
                    "best_step": best_step, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "deadline_epoch": deadline, "parameters": metadata["parameters"]}
        write_json(args.run_dir / "progress.json", progress)
        print(json.dumps(progress), flush=True)

    if not args.resume:
        record()
    train_forward = torch.compile(model.forward, dynamic=False) if settings.get("compile_forward") else model.forward
    with keep_awake():
        while time.time() < deadline - 10:
            warmup = settings["warmup_steps"]
            fraction = min(1., max(0., elapsed() / settings["budget_seconds"]))
            rate = (settings["learning_rate"] * (step + 1) / warmup if step < warmup else
                    settings["minimum_learning_rate"] + .5 * (settings["learning_rate"] - settings["minimum_learning_rate"]) * (1 + math.cos(math.pi * fraction)))
            for group in optimizer.param_groups:
                group["lr"] = rate
            inputs, targets = corpus.batch(args.phase, "train", settings["batch_size"], generator,
                                           curriculum_probability=settings["curriculum_batch_probability"],
                                           ordinal=step * settings["batch_size"], shuffle_seed=settings["seed"])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = train_forward(inputs, targets, selected_loss=args.phase == "sft")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            # This scalar sync also ensures the next data batch cannot outrun GPU work.
            number = (targets != -100).sum().item()
            scored_tokens += number
            context_positions += inputs.numel()
            if step % 200 == 0:
                print(f"step {step} | loss {loss.item():.4f} | elapsed {elapsed():.1f}s | scored {scored_tokens:,}", flush=True)
            if step % settings["evaluation_interval"] == 0:
                record()
        record(final=True)
    torch.cuda.synchronize()
    write_json(args.run_dir / "summary.json", {"status": "complete_within_time_budget", "phase": args.phase,
               "step": step, "best_step": best_step, "best_validation_loss": best,
               "scored_tokens": scored_tokens, "context_positions": context_positions,
               "elapsed_seconds": elapsed(), "parameters": metadata["parameters"],
               "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
               "finished_epoch": time.time(), "deadline_epoch": deadline})


if __name__ == "__main__":
    main()
