"""Train from random weights, or resume all training state from a local checkpoint."""

import argparse
import csv
import ctypes
import json
import math
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch

from checkpoint import atomic_save, capture_rng, read_checkpoint, restore_rng
from corpus import Corpus, DEFAULT_DATA_DIR
from model import GPTConfig, MiniGPT, require_cuda


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = ROOT / "runs" / "sanguo-mini"
METRIC_FIELDS = ["step", "train_loss", "validation_loss", "learning_rate",
                 "elapsed_seconds", "characters_seen", "gradient_norm"]


@contextmanager
def keep_awake():
    # Prevent automatic idle sleep only while this training process is running.
    active = False
    if os.name == "nt":
        active = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    try:
        yield active
    finally:
        if active:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def learning_rate_at(step, settings):
    warmup = settings["warmup_steps"]
    peak = settings["learning_rate"]
    minimum = settings["minimum_learning_rate"]
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    decay_steps = settings.get("learning_rate_decay_steps", settings["max_steps"])
    fraction = min(1.0, (step - warmup) / max(1, decay_steps - warmup))
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * fraction))


def make_optimizer(model, settings):
    # Decay matrices, but not LayerNorm scales or bias vectors.
    matrices = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    vectors = [parameter for parameter in model.parameters() if parameter.ndim < 2]
    return torch.optim.AdamW([
        {"params": matrices, "weight_decay": settings["weight_decay"]},
        {"params": vectors, "weight_decay": 0.0},
    ], lr=settings["learning_rate"], betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model, corpus, settings, device):
    was_training = model.training
    model.eval()
    # Reuse exactly the same evaluation windows at every evaluation step.
    generator = torch.Generator(device=device).manual_seed(settings["evaluation_seed"])
    losses = {}
    for split in ("train", "validation"):
        values = []
        for _ in range(settings["evaluation_batches"]):
            inputs, targets = corpus.batch(split, settings["batch_size"], model.config.context_length, generator)
            _, loss = model(inputs, targets)
            values.append(loss)
        losses[split] = torch.stack(values).mean().item()
    model.train(was_training)
    return losses


def train(args):
    device = require_cuda()
    torch.set_num_threads(4)
    run_dir = Path(args.run_dir).resolve()
    corpus = Corpus(args.data_dir, device=device)
    resume_state = read_checkpoint(args.resume) if args.resume else None
    if args.extend_to is not None and not resume_state:
        raise ValueError("--extend-to requires --resume.")
    if resume_state:
        settings = dict(resume_state["training_config"])
        if args.max_steps is not None and args.max_steps != settings["max_steps"]:
            raise ValueError("Resume preserves the saved learning-rate schedule; omit --max-steps.")
        if args.extend_to is not None:
            if args.extend_to <= max(settings["max_steps"], resume_state["step"]):
                raise ValueError("--extend-to must exceed the saved training plan and current step.")
            settings["learning_rate_decay_steps"] = settings.get("learning_rate_decay_steps", settings["max_steps"])
            settings["max_steps"] = args.extend_to
        if corpus.fingerprints != resume_state["data_fingerprints"]:
            raise ValueError("Corpus or vocabulary changed since this checkpoint.")
        config = GPTConfig(**resume_state["model_config"])
        step = resume_state["step"]
        best_loss = resume_state["best_validation_loss"]
        best_step = resume_state["best_step"]
        previous_elapsed = resume_state["elapsed_seconds"]
    else:
        if (run_dir / "latest.pt").exists() or (run_dir / "metrics.csv").exists():
            raise ValueError("Run directory already contains training state. Use --resume or a new --run-dir.")
        settings = {
            "seed": args.seed, "batch_size": args.batch_size,
            "max_steps": args.max_steps or 8000,
            "learning_rate": 3e-4, "minimum_learning_rate": 3e-5,
            "warmup_steps": 200, "weight_decay": 0.1, "gradient_clip": 1.0,
            "evaluation_interval": args.eval_interval,
            "evaluation_batches": args.eval_batches, "evaluation_seed": 12345,
            "log_interval": 100,
        }
        config = GPTConfig(vocab_size=corpus.vocabulary["vocab_size"])
        step, best_loss, best_step, previous_elapsed = 0, float("inf"), 0, 0.0
    if settings["batch_size"] < 1 or settings["max_steps"] < 1 or min(
            settings["evaluation_interval"], settings["evaluation_batches"]) < 1:
        raise ValueError("Batch size, step count and evaluation counts must be positive.")
    if args.stop_after is not None and not step < args.stop_after <= settings["max_steps"]:
        raise ValueError("--stop-after must be greater than the saved step and no greater than max_steps.")
    end_step = min(settings["max_steps"], args.stop_after or settings["max_steps"])
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.csv"
    if resume_state and metrics_path.exists():
        with metrics_path.open(encoding="utf-8", newline="") as handle:
            recorded = list(csv.DictReader(handle))
        if recorded and int(recorded[-1]["step"]) > step:
            raise ValueError("Metrics are newer than the checkpoint. Resume into a different run directory.")
    torch.manual_seed(settings["seed"])
    model = MiniGPT(config).to(device)
    optimizer = make_optimizer(model, settings)
    generator = torch.Generator(device=device).manual_seed(settings["seed"] + 1)
    if resume_state:
        model.load_state_dict(resume_state["model_state"], strict=True)
        optimizer.load_state_dict(resume_state["optimizer_state"])
        restore_rng(resume_state["rng_state"], generator)
    model.train()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    metadata = {
        "model_config": config.to_dict(), "training_config": settings,
        "parameters": parameter_count, "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__), "dtype": "float32",
        "initialization": "random_normal_std_0.02_no_pretrained_weights",
        "data_fingerprints": corpus.fingerprints,
        "train_characters": len(corpus.splits["train"]),
        "validation_characters": len(corpus.splits["validation"]),
    }
    (run_dir / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"GPU: {metadata['gpu']} | parameters: {parameter_count:,} | dtype: float32", flush=True)
    print(f"Step {step} -> {end_step}; schedule ends at {settings['max_steps']}; random initialization seed {settings['seed']}", flush=True)
    if args.resume:
        print(f"Resumed model, optimizer and RNG states from {Path(args.resume).resolve()}", flush=True)
    if args.extend_to is not None:
        print(f"Extended horizon only: learning-rate decay still ends at step {settings['learning_rate_decay_steps']}; subsequent steps keep the minimum learning rate.", flush=True)
    started = time.perf_counter()
    session_start_step = step
    torch.cuda.reset_peak_memory_stats(device)

    def elapsed():
        return previous_elapsed + time.perf_counter() - started

    def checkpoint_state():
        return {
            "format_version": 1, "step": step,
            "model_config": config.to_dict(), "training_config": settings,
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "rng_state": capture_rng(generator), "vocabulary": corpus.vocabulary,
            "data_fingerprints": corpus.fingerprints,
            "best_validation_loss": best_loss, "best_step": best_step,
            "elapsed_seconds": elapsed(), "initialization": metadata["initialization"],
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    def record_evaluation(gradient_norm=0.0):
        nonlocal best_loss, best_step
        losses = evaluate(model, corpus, settings, device)
        if not all(math.isfinite(value) for value in losses.values()):
            raise RuntimeError("Non-finite evaluation loss.")
        improved = losses["validation"] < best_loss
        if improved:
            best_loss, best_step = losses["validation"], step
        row = {
            "step": step, "train_loss": losses["train"], "validation_loss": losses["validation"],
            "learning_rate": optimizer.param_groups[0]["lr"], "elapsed_seconds": elapsed(),
            "characters_seen": step * settings["batch_size"] * config.context_length,
            "gradient_norm": gradient_norm,
        }
        write_header = not metrics_path.exists()
        with metrics_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        state = checkpoint_state()
        atomic_save(state, run_dir / "latest.pt")
        if improved:
            atomic_save(state, run_dir / "best.pt")
        if step == 0:
            atomic_save(state, run_dir / "initial.pt")
        print(f"eval step {step:5d} | train {losses['train']:.4f} | validation {losses['validation']:.4f} | best {best_loss:.4f} at {best_step} | elapsed {elapsed():.1f}s", flush=True)

    if not resume_state:
        record_evaluation()
    last_gradient_norm = 0.0
    with keep_awake() as awake_active:
        while step < end_step:
            rate = learning_rate_at(step, settings)
            for group in optimizer.param_groups:
                group["lr"] = rate
            inputs, targets = corpus.batch("train", settings["batch_size"], config.context_length, generator)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(inputs, targets)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % settings["log_interval"] == 0:
                print(f"step {step:5d} | batch loss {loss.item():.4f} | lr {rate:.6f}", flush=True)
            if step % settings["evaluation_interval"] == 0 or step == end_step:
                last_gradient_norm = gradient_norm.item()
                record_evaluation(last_gradient_norm)
        torch.cuda.synchronize(device)
        summary = {
            **metadata, "status": "complete" if step == settings["max_steps"] else "stopped_at_requested_step",
            "step": step, "best_step": best_step, "best_validation_loss": best_loss,
            "elapsed_seconds": elapsed(), "session_start_step": session_start_step,
            "session_steps": step - session_start_step,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "idle_sleep_prevention_active_during_training": awake_active,
            "resumed_from": str(Path(args.resume).resolve()) if args.resume else None,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved latest.pt and best.pt in {run_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--stop-after", type=int, help="Stop at this absolute step, keeping the full saved schedule.")
    parser.add_argument("--extend-to", type=int, help="Resume beyond the saved plan, retaining its learning-rate decay horizon and minimum rate.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=12)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
