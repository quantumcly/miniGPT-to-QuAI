"""Explicit LoRA modules with native-weight exports and deepcopy-safe references."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, original, rank, alpha):
        super().__init__()
        self.in_features, self.out_features = original.in_features, original.out_features
        self.weight, self.bias = original.weight, original.bias
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(self.weight.new_empty(rank, self.in_features))
        self.lora_B = nn.Parameter(self.weight.new_zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)


def attach_lora(model, rank=8, alpha=16., targets=("q_proj", "k_proj", "v_proj", "o_proj"), train_output_gates=False):
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA requires positive rank and finite positive alpha")
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    if not targets or not set(targets) <= allowed:
        raise ValueError(f"LoRA targets must be a subset of {sorted(allowed)}")
    if any(isinstance(layer, LoRALinear) for layer in model.modules()):
        raise ValueError("LoRA is already attached")
    gates = [layer for name, layer in model.named_modules()
             if name.endswith("self_attn.output_gate") and isinstance(layer, nn.Linear)]
    if train_output_gates and not gates:
        raise ValueError("Trainable output gates require an explicitly migrated gated model")
    matches = [(name, layer) for name, layer in model.named_modules()
               if isinstance(layer, nn.Linear) and name.rsplit('.', 1)[-1] in targets]
    if not matches:
        raise ValueError("No matching LoRA projections found")
    model.requires_grad_(False)
    for name, layer in matches:
        parent_name, child = name.rsplit('.', 1)
        setattr(model.get_submodule(parent_name), child, LoRALinear(layer, rank, alpha))
    if train_output_gates:
        for gate in gates:
            gate.requires_grad_(True)
    model.adaptation_config = {"type": "lora", "rank": rank, "alpha": alpha, "targets": list(targets),
                               "train_output_gates": train_output_gates}
    return [name for name, _ in matches]


def native_state_dict(model):
    """Merge on CPU without changing the live adapter or base weights."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()
             if not k.endswith((".lora_A", ".lora_B"))}
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            state[f"{name}.weight"] = (layer.weight.detach().cpu().float() + layer.scale *
                                      (layer.lora_B.detach().cpu().float() @ layer.lora_A.detach().cpu().float())).to(layer.weight.dtype)
    return state
