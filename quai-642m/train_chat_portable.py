"""Local post-training: dialogue SFT -> reasoning cold start -> GRPO, plus eval.

Run from the repository root: python -m trainer.train_chat --help
This trainer is deliberately single-device; rollout groups are microbatched.
"""
import sys
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'src'
sys.path.insert(0, str(ROOT))
import datasets  # noqa: F401 -- import before torch on Windows
import argparse
import hashlib
import json
import random
import time
import platform

import torch
from transformers import AutoTokenizer

from mixed_dataset import MixedDataset as ConversationDataset
from model.model_quai import QuAIConfig
from trainer.chat_rewards import read_episodes
from trainer.objective_audit import audit_objective
from trainer.portable_optimizer import build_portable_optimizer as build_optimizer
from trainer.moe_upgrade import RouterLoadGuard
from portable_chat_support import save_policy as portable_save_policy, restore_extra_rng, atomic_json
import numpy as np
from mixed_objective import weighted_ce, KIND_WEIGHTS
from trainer.moe_upgrade import collect_router_counts, update_router_bias
from trainer.chat_adapters import attach_lora
from trainer.chat_evaluation import evaluate, validation_loss, synchronize, peak_memory
from trainer.chat_training import (autocast_for, check_device, frozen_reference, grpo_update,
                                   load_policy, rollout_episode, save_policy, tokenizer_fingerprint)


save_policy = portable_save_policy


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["coldstart", "sft", "grpo", "eval"], required=True)
    p.add_argument("--init", help="Original .pth or local compatible HF export directory")
    p.add_argument("--config", help="Original architecture JSON for a legacy .pth; default: dense 64M")
    p.add_argument("--tokenizer", default=str(ROOT / "model"))
    p.add_argument("--data", required=True, help="SFT conversations JSONL or RL/eval episodes JSONL")
    p.add_argument("--output", help="New run directory; original weights are never overwritten")
    p.add_argument("--resume", action="store_true", help="Resume output/training.pt with optimizer and RNG")
    p.add_argument("--validate-only", action="store_true", help="Validate data without loading weights or training")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=["auto", "float32", "bfloat16", "float16"], default="auto")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--overflow", choices=["error", "skip"], default="error")
    p.add_argument("--supervision", choices=["all", "last"], default="all")
    p.add_argument("--target-scope", choices=["assistant", "response"], default="response",
                   help="response excludes empty thought wrappers/trailing newline but keeps meaningful reasoning and EOS")
    p.add_argument("--attention-backend", choices=["auto", "math", "cudnn", "flash", "eager", "fa4"], default=None)
    p.add_argument("--deterministic", action="store_true", help="Exact-resume mode; fused nondeterministic kernels are disallowed")
    p.add_argument("--loss-audit-every", type=int, default=50)
    p.add_argument("--tuning", choices=["full", "lora"], default="full")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.)
    p.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--lora-train-output-gates", action="store_true",
                   help="Explicitly train the small migrated attention gates alongside LoRA")
    p.add_argument("--activation-checkpointing", action="store_true", help="Dense or MoE activation recomputation")
    p.add_argument("--optimizer", choices=["adamw", "cpu-adamw"], default="adamw")
    p.add_argument("--replay-data", help="General dialogue SFT examples to retain existing behavior")
    p.add_argument("--replay-weight", type=float, default=.1)
    p.add_argument("--validation-data", help="Separate held-out SFT file for token-weighted validation CE")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--validation-samples", type=int, default=64)
    p.add_argument("--eval-candidates", type=int, default=1, help="1=greedy, >1=sampled trajectory consensus")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0, help="Optimizer windows / rollout groups; 0 means all epochs")
    p.add_argument("--learning-rate", type=float, help="Default: SFT 1e-5; GRPO 1e-6")
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--policy-updates", type=int, default=1)
    p.add_argument("--beta", type=float, default=.02)
    p.add_argument("--epsilon", type=float, default=.2)
    p.add_argument("--grad-clip", type=float, default=1.)
    p.add_argument("--thinking", action="store_true", help="RL/eval opens the trained <think> prefix")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    return p


def digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main(argv=None):
    args = parser().parse_args(argv)
    if args.stage not in {"sft", "coldstart"} or args.tuning != "full":
        raise ValueError("This audited adapter currently supports full SFT/coldstart only; MoE GRPO needs its own acceptance")
    for name in ("max_length", "max_new_tokens", "batch_size", "accumulation_steps", "epochs",
                 "policy_updates", "save_every", "eval_every", "validation_samples", "eval_candidates"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.group_size < 2 or args.max_steps < 0 or args.beta < 0 or not 0 < args.epsilon < 1:
        raise ValueError("Require group_size>=2, max_steps>=0, beta>=0, 0<epsilon<1")
    if args.grad_clip <= 0:
        raise ValueError("grad_clip must be positive")
    if args.lora_train_output_gates and args.tuning != "lora":
        raise ValueError("lora-train-output-gates requires tuning=lora")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    supervised = args.stage in {"sft", "coldstart"}
    if args.loss_audit_every < 1:
        raise ValueError("loss-audit-every must be positive")
    torch.use_deterministic_algorithms(args.deterministic)
    torch.backends.cudnn.benchmark = False
    data = (ConversationDataset(args.data, tokenizer, args.max_length, args.overflow, args.supervision, args.target_scope)
            if supervised else read_episodes(args.data))
    replay = (ConversationDataset(args.replay_data, tokenizer, args.max_length, args.overflow, target_scope=args.target_scope)
              if args.replay_data else None)
    validation = (ConversationDataset(args.validation_data, tokenizer, args.max_length, args.overflow, target_scope=args.target_scope)
                  if args.validation_data else None)
    if args.replay_weight < 0:
        raise ValueError("replay-weight cannot be negative")
    if validation is not None and digest(args.data) == digest(args.validation_data):
        raise ValueError("Validation data must differ from training data")
    print(json.dumps({"stage": args.stage, "samples": len(data),
                      "data_stats": data.stats if supervised else {}}, ensure_ascii=False), flush=True)
    if args.validate_only:
        return
    if not args.init or not args.output:
        raise ValueError("Training/evaluation requires --init and --output")
    if args.resume and args.stage == "eval":
        raise ValueError("Evaluation does not support --resume")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise ValueError("Output is not empty; choose a new directory or explicitly --resume")
    if args.resume and not (output / "training.pt").exists():
        raise ValueError("No training.pt to resume")
    device = check_device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed); np.random.seed(args.seed)
    context_factory = lambda: autocast_for(device, args.precision)
    # Validate precision before allocating models.
    with context_factory():
        pass
    config = QuAIConfig(**json.loads(Path(args.config).read_text())) if args.config else QuAIConfig()
    model, _ = load_policy(args.init, tokenizer, config)
    backend = args.attention_backend or model.config.attention_backend
    if args.deterministic and backend == "auto":
        backend = "math"
    if args.deterministic and backend in {"cudnn", "fa4"}:
        raise ValueError("cuDNN/FA4 backward is nondeterministic; use math for exact-resume checks")
    model.config.attention_backend = backend
    for layer in model.model.layers:
        layer.self_attn.backend = backend
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError("max_length exceeds the model positional limit")
    model = model.to(device)
    print(f"Strictly loaded {sum(p.numel() for p in model.parameters()):,} parameters on {device}; "
          f"attention={backend}, gate={model.config.output_attention_gate}, "
          f"target_scope={args.target_scope}, deterministic={args.deterministic}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "eval":
        if args.tuning != 'full':
            raise ValueError('Evaluate the merged model.pth; do not attach fresh adapters')
        weight_file = Path(args.init) / 'model.safetensors' if Path(args.init).is_dir() else Path(args.init)
        report = evaluate(model, tokenizer, data, output, device, context_factory,
                          args.max_length, args.max_new_tokens, args.thinking, args.eval_candidates,
                          args.max_steps, {'data_sha256': digest(args.data), 'seed': args.seed,
                                           'weight_sha256': digest(weight_file), 'device': str(device),
                                           'precision': args.precision, 'torch': torch.__version__,
                                           'attention_backend': backend, 'deterministic': args.deterministic,
                                           'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine()})
        print(json.dumps(report), flush=True)
        return

    if args.tuning == 'lora':
        targets = tuple(x.strip() for x in args.lora_targets.split(','))
        adapted = attach_lora(model, args.lora_rank, args.lora_alpha, targets, args.lora_train_output_gates)
        print(f'LoRA projections: {len(adapted)}; trainable parameters: '
              f'{sum(p.numel() for p in model.parameters() if p.requires_grad):,}', flush=True)
    model.model.activation_checkpointing = args.activation_checkpointing
    if model.config.use_moe and model.config.router_balance_strategy == 'bias' and not supervised:
        raise ValueError('Bias-balanced MoE currently supports pretraining and SFT; GRPO requires its own verified router-update schedule')
    lr = args.learning_rate if args.learning_rate is not None else (1e-5 if supervised else 1e-6)
    if lr <= 0:
        raise ValueError("learning_rate must be positive")
    optimizer = build_optimizer((p for p in model.parameters() if p.requires_grad), args.optimizer, lr=lr, weight_decay=.1)
    use_fp16 = device.type == "cuda" and (args.precision == "float16" or
               (args.precision == "auto" and not torch.cuda.is_bf16_supported()))
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    reference = None if supervised else frozen_reference(model)
    # Include all objective/data settings in the resume contract, allowing only run length and logging changes.
    settings = {k: v for k, v in vars(args).items() if k not in {
        "output", "resume", "validate_only", "epochs", "max_steps", "save_every", "device",
        "batch_size", "accumulation_steps", "activation_checkpointing", "optimizer", "init", "config", "tokenizer", "data", "validation_data", "replay_data"}}
    settings["effective_batch_size"] = args.batch_size * args.accumulation_steps
    settings["checkpoint_format"] = "chat_portable_fp32_v1"
    settings["kind_loss_weights"] = KIND_WEIGHTS
    settings["data_sha256"] = digest(args.data)
    settings["tokenizer_sha256"] = tokenizer_fingerprint(tokenizer)
    settings["model_config"] = model.config.to_dict()
    settings["replay_sha256"] = digest(args.replay_data) if replay is not None else None
    settings["validation_sha256"] = digest(args.validation_data) if validation is not None else None
    if Path(args.init).is_file():
        settings["init_sha256"] = digest(args.init)
    else:
        settings["init_sha256"] = digest(Path(args.init) / "model.safetensors")
    step, start_epoch, cursor = 0, 0, 0
    target_tokens_seen = 0
    guard = RouterLoadGuard()
    if args.resume:
        state = torch.load(output / "training.pt", map_location="cpu", weights_only=True)
        progress = state["progress"]
        if progress["settings"] != settings:
            raise ValueError("Resume settings/data/init changed; use a new output directory instead")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(progress["scaler"])
        restore_extra_rng(state)
        guard = RouterLoadGuard(state=progress["router_guard"])
        target_tokens_seen = progress["target_tokens_seen"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if device.type == "mps" and state.get("mps_rng") is not None:
            torch.mps.set_rng_state(state["mps_rng"])
        step, start_epoch, cursor = progress["step"], progress["epoch"], progress["cursor"]
        if args.max_steps and step >= args.max_steps:
            print("Resume already reached max_steps; nothing to do")
            return

    (output / "run.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    def save(epoch, next_cursor):
        save_policy(model, tokenizer, output, args.stage, optimizer,
                    {"step": step, "epoch": epoch, "cursor": next_cursor,
                     "settings": settings, "scaler": scaler.state_dict(),
                     "target_tokens_seen":target_tokens_seen, "router_guard":guard.state_dict()})

    def replay_objective():
        ids, labels = replay[(args.seed + step) % len(replay)]
        length = int((labels != -100).nonzero()[-1]) + 1
        inputs = ids[:length].unsqueeze(0).to(device)
        result = model(inputs, labels=labels[:length].unsqueeze(0).to(device),
                       attention_mask=inputs.ne(tokenizer.pad_token_id) if model.config.use_moe else None)
        return result.loss + result.aux_loss

    for epoch in range(start_epoch, args.epochs):
        indices = list(range(len(data)))
        random.Random(args.seed + epoch).shuffle(indices)
        position = cursor if epoch == start_epoch else 0
        while position < len(indices):
            authorization=json.loads((output.parent/"authorization.json").read_text())
            if (output.parent/"STOP").exists() or time.time()>=authorization["training_deadline_epoch"]:
                save(epoch,position)
                atomic_json(output/"safe-stop.json",{"reason":"STOP_or_deadline","step":step,"epoch":time.time()})
                return
            synchronize(device)
            step_start = time.perf_counter()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            if supervised:
                model.train()
                end = min(position + args.batch_size * args.accumulation_steps, len(indices))
                window = [data[i] for i in indices[position:end]]
                window_weights = [KIND_WEIGHTS[data.rows[i]["kind"]] for i in indices[position:end]]
                weighted_token_count = sum(w*int((labels[1:] != -100).sum()) for w,(_,labels) in zip(window_weights,window))
                token_count = sum(int((labels[1:] != -100).sum()) for _, labels in window)
                optimizer.zero_grad(set_to_none=True)
                logged_loss = 0.
                router_counts = None
                objective_totals = {}
                audit_now = step == 0 or (step + 1) % args.loss_audit_every == 0
                for offset in range(0, len(window), args.batch_size):
                    batch = window[offset:offset + args.batch_size]
                    ids = torch.stack([x for x, _ in batch])
                    labels = torch.stack([y for _, y in batch])
                    last_target = int((labels != -100).nonzero()[:, 1].max()) + 1
                    ids, labels = ids[:, :last_target].to(device), labels[:, :last_target].to(device)
                    fraction = (labels[:, 1:] != -100).sum() / token_count
                    with context_factory():
                        # Only right padding is used. Causality hides it from valid targets,
                        # and -100 removes its loss; no explicit mask is needed to disable SDPA.
                        result = model(ids, labels=labels, attention_mask=ids.ne(tokenizer.pad_token_id) if model.config.use_moe else None)
                        batch_weights = window_weights[offset:offset+len(batch)]
                        weighted_fraction = sum(w*int((y[1:] != -100).sum()) for w,(_,y) in zip(batch_weights,batch)) / weighted_token_count
                        loss = weighted_ce(result.logits, labels, batch_weights, weighted_token_count) + result.aux_loss*weighted_fraction
                    if model.config.use_moe: router_counts = collect_router_counts(model, router_counts)
                    if audit_now:
                        audit = audit_objective(result.logits.detach(), labels, tokenizer.eos_token_id)
                        if abs(audit["mean_loss"] - float(result.loss.detach())) > 5e-4:
                            raise ValueError("Model loss differs from independently shifted token CE")
                        for key, value in audit.items():
                            if key != "mean_loss":
                                objective_totals[key] = objective_totals.get(key, 0) + value
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite SFT loss")
                    scaler.scale(loss).backward()
                    logged_loss += float(loss.detach())
                replay_value = 0.
                if replay is not None and args.replay_weight > 0:
                    with context_factory():
                        replay_loss = replay_objective()
                    if model.config.use_moe: router_counts = collect_router_counts(model, router_counts)
                    if not torch.isfinite(replay_loss):
                        raise FloatingPointError('Nonfinite replay loss')
                    scaler.scale(args.replay_weight * replay_loss).backward()
                    replay_value = float(replay_loss.detach())
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                if model.config.use_moe: update_router_bias(model, router_counts)
                row = {"loss": logged_loss, "replay_loss": replay_value, "supervised_tokens": token_count,
                       "weighted_target_tokens": weighted_token_count, "kind_loss_weights": KIND_WEIGHTS,
                       "grad_norm": float(grad_norm), "updated": True}
                if objective_totals:
                    row["objective_audit"] = objective_totals
                target_tokens_seen += token_count
                row["target_tokens_seen"] = target_tokens_seen
                report=guard.observe([x.cpu().tolist() for x in router_counts],step+1)
                row["router_guard"]={k:v for k,v in report.items() if k!="layers"}
                row["router_guard"].update(min_share=min(x["min_share"] for x in report["layers"]),max_cv=max(x["cv"] for x in report["layers"]),min_effective_experts=min(x["effective_experts"] for x in report["layers"]))
                position = end
                if report["stop_requested"]:
                    step += 1;save(epoch,position)
                    atomic_json(output/"safe-stop.json",{"reason":"router_guard","step":step,"epoch":time.time()})
                    return
            else:
                episode = data[indices[position]]
                with context_factory():
                    trajectories = [rollout_episode(model, tokenizer, episode, args.max_length,
                                                   args.max_new_tokens, args.thinking) for _ in range(args.group_size)]
                row = grpo_update(model, reference, trajectories, optimizer, scaler, context_factory,
                                  args.max_new_tokens, len(episode["turns"]), args.beta,
                                  args.epsilon, args.policy_updates, args.grad_clip,
                                  replay_objective if replay is not None else None, args.replay_weight)
                row.update(reward=sum(t["reward"] for t in trajectories) / len(trajectories),
                           overflow=sum(t["overflow"] for t in trajectories),
                           completed=sum(t["terminated"] for r in trajectories for t in r["traces"]))
                position += 1
            step += 1
            row.update(step=step, epoch=epoch + 1)
            synchronize(device)
            row.update(seconds=time.perf_counter() - step_start, cuda_peak_allocated_mib=peak_memory(device))
            done = bool(args.max_steps and step >= args.max_steps)
            if validation is not None and (step % args.eval_every == 0 or done or position == len(indices)):
                row['validation_loss'] = validation_loss(model, validation, device, context_factory, args.validation_samples)
            atomic_json(output/"progress.json",row)
            print(json.dumps(row), flush=True)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            if step % args.save_every == 0 or position == len(indices) or done:
                save(epoch, position)
            if done:
                return
        cursor = 0


if __name__ == "__main__":
    main()
