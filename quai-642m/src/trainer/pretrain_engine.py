# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Raw-text pretraining with token-weighted updates and strict FP32 recovery."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import time
import datasets
import numpy as np
import torch
from transformers import AutoTokenizer
from dataset.pretrain_corpus import TokenCorpus, file_hash
from model.model_quai import QuAIConfig, QuAIForCausalLM
from trainer.chat_training import autocast_for, check_device, load_policy, save_policy, tokenizer_fingerprint
from trainer.objective_audit import audit_objective
from trainer.cpu_adamw import build_optimizer
from trainer.portable_optimizer import build_portable_optimizer
from trainer.portable_state import (FORMAT as PORTABLE_FORMAT, semantic_contract,
    runtime_record, validate_resume, lineage_for)
from trainer.moe_upgrade import (routing_statistics, collect_router_counts, update_router_bias,
    collect_router_observations, router_observation_summary, router_gradient_summary, RouterLoadGuard)
from trainer.moe_upgrade import collect_source_router_counts

ROOT = Path(__file__).resolve().parents[1]


def microbatches(indices, lengths, batch_size, token_budget=0):
    """Independent documents share a batch, never an attention sequence."""
    if not token_budget:
        for start in range(0, len(indices), batch_size):
            yield indices[start:start + batch_size]
        return
    start = 0
    maximum = 0
    for position, index in enumerate(indices):
        length = int(lengths[index])
        if length > token_budget:
            raise ValueError('A single document chunk exceeds the micro token budget')
        candidate = max(maximum, length)
        if position > start and (position - start + 1) * candidate > token_budget:
            yield indices[start:position]
            start, maximum = position, length
        else:
            maximum = candidate
    if start < len(indices):
        yield indices[start:]


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    for _ in range(100):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(.05)
    raise RuntimeError(f"Cannot atomically replace {path}")


@contextmanager
def process_lock(path):
    with Path(path).open("a+b") as f:
        f.seek(0); f.write(b"0"); f.flush(); f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt": msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def learning_rate(tokens, total, peak, warmup_fraction, minimum_ratio):
    fraction = tokens / max(total, 1)
    if warmup_fraction and fraction < warmup_fraction:
        return peak * fraction / warmup_fraction
    phase = min(1., max(0., (fraction - warmup_fraction) / (1 - warmup_fraction)))
    return peak * (minimum_ratio + (1 - minimum_ratio) * .5 * (1 + math.cos(math.pi * phase)))


def source_fingerprint():
    paths = ["trainer/pretrain_engine.py", "trainer/train_pretrain.py", "dataset/pretrain_corpus.py",
             "model/model_quai.py", "model/flash_backend.py", "trainer/chat_training.py",
             "trainer/chat_adapters.py", "trainer/objective_audit.py", "trainer/cpu_adamw.py", "trainer/moe_upgrade.py",
             "trainer/portable_optimizer.py", "trainer/portable_state.py"]
    return {name: file_hash(ROOT / name) for name in paths}


def parameter_digest(model):
    digest=hashlib.sha256()
    for name,value in model.named_parameters():
        digest.update(name.encode()+b'\0')
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def evaluate_loss(model, corpus, device, context, batch_size, pad_id):
    was_training = model.training
    model.eval(); totals = {}
    try:
        for start in range(0, len(corpus), batch_size):
            groups = {}
            for i in range(start, min(len(corpus), start + batch_size)):
                groups.setdefault(int(corpus.index[i]["source"]), []).append(i)
            for source, items in groups.items():
                ids, labels = corpus.batch(items, pad_id)
                ids, labels = ids.to(device), labels.to(device)
                count = int((labels[:, 1:] != -100).sum())
                mask = ids.ne(pad_id) if model.config.use_moe else None
                with context(): result = model(ids, labels=labels, attention_mask=mask)
                if not bool(torch.isfinite(result.loss)): raise FloatingPointError("Nonfinite validation loss")
                item = totals.setdefault(source, [0., 0])
                item[0] += float(result.loss) * count; item[1] += count
    finally:
        model.train(was_training)
    names = {v: k for k, v in corpus.manifest["sources"].items()}
    return {"loss": sum(x[0] for x in totals.values()) / sum(x[1] for x in totals.values()),
            "target_tokens": sum(x[1] for x in totals.values()),
            "by_source": {names[k]: {"loss": x[0] / x[1], "target_tokens": x[1]} for k, x in totals.items()}}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    init = p.add_mutually_exclusive_group(required=True)
    init.add_argument("--init", type=Path)
    init.add_argument("--random-init", action="store_true")
    p.add_argument("--config", type=Path)
    p.add_argument("--tokenizer", type=Path, default=ROOT / "model")
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--validation-corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--precision", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    p.add_argument("--attention-backend", choices=["auto", "math", "cudnn", "fa4", "flash", "eager"], default="cudnn")
    p.add_argument("--deterministic", action="store_true")
    for name, default in [("batch-size", 8), ("accumulation-steps", 32), ("epochs", 1),
                          ("bucket-size", 512), ("seed", 42), ("save-every", 256),
                          ("validation-every", 1024), ("audit-every", 128), ("log-every", 16), ("max-updates", 0)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--warmup-fraction", type=float, default=.02)
    p.add_argument("--minimum-lr-ratio", type=float, default=.1)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--grad-clip", type=float, default=1.)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--activation-checkpointing", action="store_true")
    p.add_argument("--optimizer", choices=["adamw", "cpu-adamw"], default="adamw",
                   help="cpu-adamw keeps FP32 Adam moments on CPU for large MoE runs")
    p.add_argument("--micro-token-budget", type=int, default=0,
                   help="Optional B*max_length budget; update window still batch-size*accumulation-steps chunks")
    p.add_argument("--router-load-guard", action="store_true", help="Persistent 16-update expert utilization gate")
    p.add_argument("--portable", action="store_true", help="Strict semantic contract with portable CPU FP32 state")
    p.add_argument("--import-legacy", type=Path, help="Import a complete legacy checkpoint into a NEW output")
    p.add_argument("--legacy-source-manifest", type=Path, help="Trusted original trainer SHA256 identity")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if any(getattr(args, k) < 1 for k in ["batch_size", "accumulation_steps", "epochs", "save_every", "validation_every", "audit_every", "log_every"]):
        raise ValueError("Counts must be positive")
    if args.learning_rate <= 0 or not 0 <= args.warmup_fraction < 1 or not 0 < args.minimum_lr_ratio <= 1 or args.max_updates < 0 or args.bucket_size < 0:
        raise ValueError("Invalid learning schedule/count")
    if args.weight_decay < 0 or args.grad_clip <= 0 or args.micro_token_budget < 0: raise ValueError("Invalid optimizer settings")
    if args.deterministic and args.attention_backend in {"cudnn", "fa4"}:
        raise ValueError("Use math/eager for deterministic CUDA acceptance")
    if args.import_legacy and (not args.portable or args.resume or not args.legacy_source_manifest):
        raise ValueError("Legacy import needs --portable, trusted source manifest and a new output")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise ValueError("Choose a new output directory; never overwrite an existing run")
    output.mkdir(parents=True, exist_ok=True)
    with process_lock(output / "process.lock"):
        try:
            return train(args, output)
        except Exception as exc:
            atomic_json(output / "failure.json", {"error": repr(exc), "epoch": time.time()})
            raise


def train(args, output):
    started = time.time()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(args.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = check_device(args.device)
    if device.type != "cuda" and args.precision != "float32": raise ValueError("CPU acceptance uses explicit float32")
    context = lambda: autocast_for(device, args.precision)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    fp = tokenizer_fingerprint(tokenizer)
    corpus, validation = TokenCorpus(args.corpus, fp), TokenCorpus(args.validation_corpus, fp)
    if corpus.manifest["content_digest"] == validation.manifest["content_digest"]:
        raise ValueError("Training and validation corpora are the same")
    config = QuAIConfig(**json.loads(args.config.read_text(encoding="utf-8"))) if args.config else QuAIConfig()
    model = QuAIForCausalLM(config) if args.random_init else load_policy(args.init, tokenizer, config)[0]
    if args.random_init and config.vocab_size != len(tokenizer): raise ValueError("Tokenizer vocabulary differs")
    if corpus.manifest["max_length"] > model.config.max_position_embeddings: raise ValueError("Corpus exceeds position limit")
    backend = "math" if args.deterministic and args.attention_backend == "auto" else args.attention_backend
    model.config.attention_backend = backend
    for layer in model.model.layers: layer.self_attn.backend = backend
    model.model.activation_checkpointing = args.activation_checkpointing
    initial_parameter_sha256=parameter_digest(model)
    model.to(device)
    build = build_portable_optimizer if args.portable else build_optimizer
    optimizer = build(model.parameters(), args.optimizer, lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.precision == "float16")
    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in {"output", "resume", "max_updates", "save_every", "validation_every", "audit_every", "log_every"}}
    settings.update(corpus=corpus.manifest, validation=validation.manifest, tokenizer_fingerprint=fp,
        model_config=model.config.to_dict(), init_sha256=file_hash(args.init) if args.init else None,
        initial_parameter_sha256=initial_parameter_sha256,
        source_sha256=source_fingerprint(), torch_version=str(torch.__version__), numpy_version=np.__version__)
    total_tokens = corpus.manifest["target_tokens"] * args.epochs
    epoch, cursor, step, tokens_seen = 0, 0, 0, 0
    visited = np.zeros(len(corpus), dtype=np.bool_)
    coverage = {name: {"chunks": 0, "target_tokens": 0} for name in corpus.manifest["sources"]}
    before = None
    load_guard=RouterLoadGuard() if args.router_load_guard else None
    if load_guard is not None and not model.config.use_moe: raise ValueError('Router guard requires MoE')
    lineage, runtime_history, saved_cuda_rng = [], [], []
    if args.resume or args.import_legacy:
        checkpoint = args.import_legacy if args.import_legacy else output / "training.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if args.portable:
            trusted = json.loads(args.legacy_source_manifest.read_text('utf-8')) if args.import_legacy else None
            validate_resume(state, settings, corpus, trusted)
            lineage = lineage_for(state, checkpoint, file_hash(checkpoint))
            runtime_history = list(state.get('runtime_history', []))
        elif state.get("format") != "raw_pretrain_fp32_v1" or state["settings"] != settings:
            raise ValueError("Resume architecture/data/init/schedule/code contract differs")
        model.load_state_dict(state["model"], strict=True); optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, cursor, step, tokens_seen = (state[k] for k in ["epoch", "cursor", "step", "tokens_seen"])
        visited = state["visited"].numpy().copy()
        coverage, before = state["coverage"], state["validation_before"]
        if load_guard is not None:
            load_guard=RouterLoadGuard(state=state['router_load_state'])
            if load_guard.last_step!=step: raise ValueError('Router guard/checkpoint positions differ')
        torch.set_rng_state(state["torch_rng"])
        saved_cuda_rng = state['cuda_rng']
        if device.type == "cuda" and saved_cuda_rng:
            if len(saved_cuda_rng) != torch.cuda.device_count():
                raise ValueError('CUDA RNG device count differs; no implicit reseed')
            torch.cuda.set_rng_state_all(saved_cuda_rng)
        random.setstate(state["python_rng"])
        ns = state["numpy_rng"]
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        del state
    if args.portable:
        runtime_history.append(runtime_record(settings))
    atomic_json(output / "run.json", {"settings": settings, "planned_target_tokens": total_tokens,
        "parameters": sum(p.numel() for p in model.parameters()), "pid": os.getpid(), "started_epoch": started})
    if before is None:
        before = evaluate_loss(model, validation, device, context, args.batch_size, tokenizer.pad_token_id)
        atomic_json(output / "validation-before.json", before)

    def save(next_epoch, next_cursor):
        save_policy(model, tokenizer, output, "continued_pretraining")
        ns = np.random.get_state()
        state = {"format": PORTABLE_FORMAT if args.portable else "raw_pretrain_fp32_v1", "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "settings": settings,
            "epoch": next_epoch, "cursor": next_cursor, "step": step, "tokens_seen": tokens_seen,
            "visited": torch.from_numpy(visited.copy()), "coverage": coverage, "validation_before": before,
            "router_load_state": load_guard.state_dict() if load_guard is not None else None,
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else saved_cuda_rng,
            "python_rng": random.getstate(), "numpy_rng": (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4])}
        if args.portable:
            state.update(portable_contract=semantic_contract(settings), lineage=lineage,
                         runtime_history=runtime_history)
        torch.save(state, output / "training.pt.tmp"); os.replace(output / "training.pt.tmp", output / "training.pt")

    names = {v: k for k, v in corpus.manifest["sources"].items()}
    window_size = args.batch_size * args.accumulation_steps
    for current_epoch in range(epoch, args.epochs):
        order = corpus.order(args.seed, current_epoch, args.bucket_size)
        position = cursor if current_epoch == epoch else 0
        if position == 0 and current_epoch > epoch: visited[:] = False
        while position < len(order):
            indices = order[position:position + window_size]
            if visited[indices].any(): raise ValueError("Duplicate chunk within an epoch")
            target_count = int((corpus.index["length"][indices].astype(np.uint64) - 1).sum())
            lr = learning_rate(tokens_seen + .5 * target_count, total_tokens, args.learning_rate, args.warmup_fraction, args.minimum_lr_ratio)
            for group in optimizer.param_groups: group["lr"] = lr
            if device.type == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter(); model.train(); optimizer.zero_grad(set_to_none=True)
            logged_loss, logged_ce, logged_aux, padded, audits = 0., 0., 0., 0, {}
            router_counts = None
            router_observations = None
            source_router_counts = None
            micro_count = 0
            for items in microbatches(indices, corpus.index['length'], args.batch_size, args.micro_token_budget):
                micro_count += 1
                ids, labels = corpus.batch(items, tokenizer.pad_token_id)
                count = int((labels[:, 1:] != -100).sum())
                padded += ids.numel() - int(corpus.index["length"][items].sum())
                ids, labels = ids.to(device), labels.to(device)
                with context():
                    mask = ids.ne(tokenizer.pad_token_id) if model.config.use_moe else None
                    result = model(ids, labels=labels, attention_mask=mask)
                    loss = (result.loss + result.aux_loss) * (count / target_count)
                if model.config.use_moe: router_counts = collect_router_counts(model, router_counts)
                if model.config.use_moe and model.config.router_diagnostics:
                    router_observations=collect_router_observations(model,router_observations)
                    source_grid=torch.as_tensor(corpus.index['source'][items].astype(np.int64),device=device)[:,None].expand_as(ids)
                    source_router_counts=collect_source_router_counts(model,source_grid,mask,len(names),source_router_counts)
                if not bool(torch.isfinite(loss)): raise FloatingPointError("Nonfinite raw-text loss")
                if step == 0 or (step + 1) % args.audit_every == 0:
                    audit = audit_objective(result.logits.detach(), labels, tokenizer.eos_token_id)
                    if abs(audit["mean_loss"] - float(result.loss.detach())) > 5e-4 or audit["target_tokens"] != count:
                        raise ValueError("Independent next-token CE/count mismatch")
                    for key, value in audit.items():
                        if key != "mean_loss": audits[key] = audits.get(key, 0) + value
                scaler.scale(loss).backward(); logged_loss += float(loss.detach())
                logged_ce += float(result.loss.detach()) * count / target_count
                logged_aux += float(result.aux_loss.detach()) * count / target_count
            if device.type == "cuda": torch.cuda.synchronize()
            forward_backward_seconds = time.perf_counter() - tick
            optimizer_started = time.perf_counter()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            gradient_report=router_gradient_summary(model) if model.config.use_moe and model.config.router_diagnostics else None
            scaler.step(optimizer); scaler.update()
            if model.config.use_moe: update_router_bias(model, router_counts)
            visited[indices] = True
            for sid in np.unique(corpus.index["source"][indices]):
                rows = indices[corpus.index["source"][indices] == sid]
                coverage[names[int(sid)]]["chunks"] += len(rows)
                coverage[names[int(sid)]]["target_tokens"] += int((corpus.index["length"][rows].astype(np.uint64) - 1).sum())
            position += len(indices); step += 1; tokens_seen += target_count
            if device.type == "cuda": torch.cuda.synchronize()
            row = {"step": step, "epoch": current_epoch + 1, "cursor": position, "loss": logged_loss,
                "target_tokens": target_count, "tokens_seen": tokens_seen, "learning_rate": lr,
                "grad_norm": float(grad), "updated": True, "padding_tokens": padded,
                "cross_entropy_loss": logged_ce, "router_aux_loss": logged_aux,
                "micro_batches": micro_count, "micro_token_budget": args.micro_token_budget,
                "forward_backward_seconds": forward_backward_seconds,
                "optimizer_seconds": time.perf_counter() - optimizer_started,
                "seconds": time.perf_counter() - tick,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None}
            if model.config.use_moe:
                row["routing"] = routing_statistics(model)
                row["routing_window_assignments"] = [counts.cpu().tolist() for counts in router_counts]
                expected=model.config.num_experts_per_tok*(target_count+len(indices))
                if any(sum(counts)!=expected for counts in row['routing_window_assignments']):
                    raise ValueError('Expert assignments differ from valid input token accounting')
                if load_guard is not None:
                    row['router_load_acceptance']=load_guard.observe(row['routing_window_assignments'],step)
                if router_observations is not None:
                    row['router_observations']=router_observation_summary(router_observations)
                    row['router_gradients']=gradient_report
                    by_source=source_router_counts.cpu().tolist()
                    row['routing_assignments_by_source']={names[sid]:[layer[sid] for layer in by_source]
                        for sid in range(len(names)) if sum(sum(layer[sid]) for layer in by_source)>0}
            if audits: row["objective_audit"] = audits
            done = position == len(order)
            router_stop=row.get('router_load_acceptance',{}).get('stop_requested',False)
            stopping = bool(args.max_updates and step >= args.max_updates) or (output / "STOP").exists() or router_stop
            if step % args.validation_every == 0 or done:
                row["validation"] = evaluate_loss(model, validation, device, context, args.batch_size, tokenizer.pad_token_id)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as f: f.write(json.dumps(row) + "\n")
            atomic_json(output / "progress.json", {**row, "status": "running", "planned_tokens": total_tokens,
                "coverage": coverage, "unique_chunks_this_epoch": int(visited.sum()), "pid": os.getpid(), "updated_epoch": time.time()})
            if step % args.log_every == 0 or step == 1 or done: print(json.dumps(row), flush=True)
            if step % args.save_every == 0 or done or stopping: save(current_epoch, position)
            if stopping and not (done and current_epoch + 1 == args.epochs):
                atomic_json(output / "result.json", {"status": "stopped_at_safe_checkpoint", "step": step, "tokens_seen": tokens_seen,
                    "stop_reason":"router_load_guard" if router_stop else "requested_boundary"})
                return
        assert bool(visited.all()); cursor = 0
    assert tokens_seen == total_tokens
    after = evaluate_loss(model, validation, device, context, args.batch_size, tokenizer.pad_token_id)
    restored, _ = load_policy(output / "model.pth", tokenizer)
    if not all(bool(torch.isfinite(v).all()) for v in restored.state_dict().values()):
        raise FloatingPointError("Nonfinite exported weight")
    result = {"status": "completed", "started_process_epoch": started, "finished_epoch": time.time(),
        "process_wall_seconds": time.time() - started, "optimizer_updates": step, "target_tokens": tokens_seen,
        "epochs": args.epochs, "coverage": coverage, "all_chunks_once_per_epoch": True,
        "validation_before": before, "validation_after": after, "validation_improved": after["loss"] < before["loss"],
        "strict_export_finite": True, "checkpoint": str(output / "model.pth"), "checkpoint_sha256": file_hash(output / "model.pth")}
    atomic_json(output / "result.json", result); print(json.dumps(result), flush=True)
