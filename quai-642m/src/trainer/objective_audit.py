"""Independent token-level checks of the model's shifted causal objective."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def audit_objective(logits, labels, eos_id):
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits[B,T,V] and labels[B,T] without broadcasting")
    target = labels[:, 1:]
    valid = target != -100
    if not bool(valid.any()):
        raise ValueError("No next-token targets")
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                             target.reshape(-1), ignore_index=-100, reduction="none").reshape_as(target)
    prediction = logits[:, :-1].argmax(-1)
    result = {"target_tokens": int(valid.sum()), "loss_sum": float(losses[valid].sum())}
    for name, mask in [("content", valid & (target != eos_id)), ("eos", valid & (target == eos_id))]:
        count = int(mask.sum())
        result[name + "_tokens"] = count
        result[name + "_loss_sum"] = float(losses[mask].sum())
        result[name + "_correct_tokens"] = int((prediction[mask] == target[mask]).sum())
    result["mean_loss"] = result["loss_sum"] / result["target_tokens"]
    return result
