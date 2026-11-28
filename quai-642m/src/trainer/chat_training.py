# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
"""Weight-compatible SFT and multi-turn, verifiable-reward GRPO primitives."""
import copy
import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from dataset.dialogue import render_chat
from model.model_quai import QuAIConfig, QuAIForCausalLM
from trainer.chat_rewards import verify
from trainer.chat_adapters import native_state_dict


def tokenizer_fingerprint(tokenizer):
    data = {"vocab": tokenizer.get_vocab(), "template": tokenizer.chat_template}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def load_policy(path, tokenizer, config=None):
    """Strictly load legacy .pth, our checkpoints, or compatible Qwen3 exports."""
    path = Path(path)
    metadata = None
    if path.is_dir():
        config_path = path / "config.json"
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        if config_data.get("model_type") not in {"quai", "qwen3"}:
            raise ValueError("Only native QuAI and matching dense Qwen3 exports are supported")
        if config_data.get("attention_bias") or config_data.get("use_sliding_window") or config_data.get("rope_scaling"):
            raise ValueError("Export has an incompatible attention/RoPE configuration")
        config = QuAIConfig(**config_data)
        from transformers import AutoTokenizer
        exported_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if tokenizer_fingerprint(exported_tokenizer) != tokenizer_fingerprint(tokenizer):
            raise ValueError("Checkpoint tokenizer/template differs; pass its tokenizer explicitly")
        weights = load_file(str(path / "model.safetensors"))
    else:
        sidecar = path.with_suffix(".json")
        if sidecar.exists():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            config = QuAIConfig(**metadata["config"])
            if metadata["tokenizer_sha256"] != tokenizer_fingerprint(tokenizer):
                raise ValueError("Checkpoint tokenizer/template fingerprint mismatch")
        if config is None:
            raise ValueError("Legacy .pth needs its original architecture config")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if "model" in weights:
            weights = weights["model"]
        elif "state_dict" in weights:
            weights = weights["state_dict"]
    if len(tokenizer) != config.vocab_size:
        raise ValueError(f"Tokenizer size {len(tokenizer)} != model vocabulary {config.vocab_size}")
    model = QuAIForCausalLM(config)
    # HF safetensors stores a shared embedding only once. No other missing key is allowed.
    if config.tie_word_embeddings:
        a, b = "model.embed_tokens.weight", "lm_head.weight"
        if a in weights and b in weights and not torch.equal(weights[a], weights[b]):
            raise ValueError("Checkpoint tied embedding tensors disagree")
        if a in weights and b not in weights:
            weights[b] = weights[a]
        if b in weights and a not in weights:
            weights[a] = weights[b]
    model.load_state_dict(weights, strict=True)
    return model, metadata


def save_policy(model, tokenizer, directory, stage, optimizer=None, progress=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Native tensors plus the adjacent metadata define the architecture. Gated
    # exports require this upgraded model implementation, not the legacy class.
    weights = native_state_dict(model)
    torch.save(weights, directory / "model.pth.tmp")
    os.replace(directory / "model.pth.tmp", directory / "model.pth")
    metadata = {"config": model.config.to_dict(), "stage": stage,
                "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
                "adaptation": getattr(model, "adaptation_config", {"type": "full"})}
    tmp = directory / "model.json.tmp"
    tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, directory / "model.json")
    if optimizer is not None:
        training_weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        state = {"model": training_weights, "optimizer": optimizer.state_dict(), "progress": progress,
                 "metadata": metadata, "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                 "mps_rng": torch.mps.get_rng_state() if next(model.parameters()).device.type == "mps" else None}
        torch.save(state, directory / "training.pt.tmp")
        os.replace(directory / "training.pt.tmp", directory / "training.pt")


def autocast_for(device, precision="auto"):
    device = torch.device(device)
    if device.type != "cuda":
        if precision not in {"auto", "float32"}:
            raise ValueError("CPU/MPS training uses float32 in this implementation")
        return nullcontext()
    if precision == "float32":
        return nullcontext()
    if precision == "auto":
        precision = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    if precision == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bfloat16; choose float16")
    return torch.autocast("cuda", dtype=getattr(torch, precision))


def check_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; refusing CPU fallback")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable; refusing CPU fallback")
    if device.type not in {"cuda", "cpu", "mps"}:
        raise ValueError("Supported devices: cuda, cpu, mps")
    return device


@torch.no_grad()
def sample_answer(model, prompt, eos_id, max_new_tokens, greedy=False):
    """Unfiltered temperature=1 sampling: rollout and GRPO log-probs agree."""
    model.eval()
    ids = torch.tensor([prompt], device=next(model.parameters()).device)
    generated, past = [], None
    for _ in range(max_new_tokens):
        output = model(ids if past is None else ids[:, -1:], past_key_values=past,
                       use_cache=True, logits_to_keep=1)
        logits = output.logits[0, -1].float()
        token = logits.argmax() if greedy else torch.multinomial(logits.softmax(-1), 1)[0]
        generated.append(int(token))
        past = output.past_key_values
        ids = torch.cat([ids, token.reshape(1, 1)], dim=1)
        if generated[-1] == eos_id:
            break
    return generated


def completion_logps(model, prompt, response):
    ids = torch.tensor([prompt + response], device=next(model.parameters()).device)
    output = model(ids[:, :-1], logits_to_keep=len(response))
    targets = ids[:, len(prompt):]
    return F.log_softmax(output.logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(0).squeeze(-1)


@torch.no_grad()
def rollout_episode(model, tokenizer, episode, max_length, max_new_tokens, thinking=False, greedy=False):
    """Scripted users interact with the policy's own preceding answers, not gold answers."""
    messages = [{"role": "system", "content": episode.get("system", "You are a helpful assistant.")}]
    traces, rewards = [], []
    for turn in episode["turns"]:
        messages.append({"role": "user", "content": turn["user"]})
        prompt_text = render_chat(tokenizer, messages, generation=True, thinking=thinking)
        prompt = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        if len(prompt) + max_new_tokens > max_length:
            # No silent history truncation during learning. This trajectory fails the remaining turns.
            return {"traces": traces, "reward": sum(rewards) / len(episode["turns"]),
                    "turn_rewards": rewards + [0.] * (len(episode["turns"]) - len(rewards)), "overflow": True}
        response = sample_answer(model, prompt, tokenizer.eos_token_id, max_new_tokens, greedy)
        terminated = bool(response) and response[-1] == tokenizer.eos_token_id
        text_ids = response[:-1] if terminated else response
        text = tokenizer.decode(text_ids, skip_special_tokens=False)
        # A thinking prefix was already in the prompt; retain it in future history and verification.
        content = ("<think>\n" if thinking else "") + text
        rewards.append(verify(content, turn["verifier"], terminated))
        traces.append({"prompt": prompt, "response": response, "text": content,
                       "terminated": terminated})
        messages.append({"role": "assistant", "content": content})
    return {"traces": traces, "reward": sum(rewards) / len(rewards),
            "turn_rewards": rewards, "overflow": False}


def group_advantages(rewards):
    values = torch.tensor(rewards, dtype=torch.float32)
    return (values - values.mean()) / (values.std(unbiased=False) + 1e-4)


def clipped_objective(logps, old_logps, ref_logps, advantage, epsilon, beta):
    ratio = (logps - old_logps).exp()
    policy = -torch.minimum(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)
    delta = ref_logps - logps
    kl = delta.exp() - delta - 1
    # Importance-weighted k3 KL; old samples were generated by the frozen rollout policy.
    return policy + beta * ratio * kl


def grpo_update(model, reference, trajectories, optimizer, scaler, context_factory,
                max_new_tokens, num_turns, beta=.02, epsilon=.2, updates=1, grad_clip=1.,
                replay_loss=None, replay_weight=0.):
    """Sequential trajectory microbatches; all policy updates occur after collecting the group.

    Constant G * turns * max_new_tokens normalization avoids per-answer length
    normalization. This is a GRPO-style objective with Dr.GRPO-style scaling.
    """
    model.eval()  # Disable dropout while retaining autograd.
    advantages = group_advantages([t["reward"] for t in trajectories])
    if not bool(advantages.abs().max() > 0) or any(t["overflow"] for t in trajectories):
        reason = "context_overflow" if any(t["overflow"] for t in trajectories) else "equal_rewards"
        return {"updated": False, "skip_reason": reason, "loss": 0.,
                "advantage_std": float(advantages.std(unbiased=False))}
    with torch.no_grad(), context_factory():
        for trajectory in trajectories:
            for trace in trajectory["traces"]:
                trace["old"] = completion_logps(model, trace["prompt"], trace["response"]).cpu()
                trace["ref"] = completion_logps(reference, trace["prompt"], trace["response"]).cpu()
    denominator = len(trajectories) * num_turns * max_new_tokens
    total_loss, total_replay = 0., 0.
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        for trajectory, advantage in zip(trajectories, advantages):
            for trace in trajectory["traces"]:
                with context_factory():
                    logps = completion_logps(model, trace["prompt"], trace["response"])
                    loss = clipped_objective(logps, trace["old"].to(logps.device),
                                             trace["ref"].to(logps.device), advantage.to(logps.device),
                                             epsilon, beta).sum() / denominator
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite GRPO loss")
                scaler.scale(loss).backward()
                total_loss += float(loss.detach())
        if replay_loss is not None and replay_weight > 0:
            with context_factory():
                auxiliary = replay_weight * replay_loss()
            if not torch.isfinite(auxiliary):
                raise FloatingPointError("Nonfinite replay loss")
            scaler.scale(auxiliary).backward()
            total_replay += float(auxiliary.detach())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
    return {"updated": True, "loss": total_loss / updates,
            "weighted_replay_loss": total_replay / updates,
            "advantage_std": float(advantages.std(unbiased=False))}


def frozen_reference(model):
    return copy.deepcopy(model).eval().requires_grad_(False)
