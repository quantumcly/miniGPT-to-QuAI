"""Our random-initialized 68M decoder: RMSNorm, RoPE, SwiGLU and full cuDNN SDPA."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass(frozen=True)
class ModernConfig:
    vocab_size: int = 7680
    context_length: int = 1024
    embedding_dim: int = 768
    num_layers: int = 8
    num_heads: int = 12
    feedforward_dim: int = 2048
    dropout: float = 0.0
    attention_backend: str = "cudnn"

    def __post_init__(self):
        if self.embedding_dim % self.num_heads or (self.embedding_dim // self.num_heads) % 2:
            raise ValueError("Heads must evenly divide the width and have an even dimension.")
        if self.attention_backend not in ("cudnn", "efficient", "auto"):
            raise ValueError("Unknown attention backend.")

    def to_dict(self):
        return asdict(self)


class RotaryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.num_heads
        self.head_dim = config.embedding_dim // self.heads
        self.qkv = nn.Linear(config.embedding_dim, 3 * config.embedding_dim, bias=False)
        self.projection = nn.Linear(config.embedding_dim, config.embedding_dim, bias=False)
        self.dropout = config.dropout
        frequency = 10000.0 ** (-torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        phase = torch.outer(torch.arange(config.context_length).float(), frequency)
        self.register_buffer("cosine", phase.cos().repeat_interleave(2, -1)[None, None], persistent=False)
        self.register_buffer("sine", phase.sin().repeat_interleave(2, -1)[None, None], persistent=False)

    def rotate(self, tensor):
        pairs = tensor.reshape(*tensor.shape[:-1], -1, 2)
        perpendicular = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
        length = tensor.shape[-2]
        return (tensor * self.cosine[:, :, :length].to(tensor.dtype)
                + perpendicular * self.sine[:, :, :length].to(tensor.dtype))

    def forward(self, hidden):
        batch, length, width = hidden.shape
        query, key, value = [item.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
                             for item in self.qkv(hidden).chunk(3, -1)]
        query, key = self.rotate(query), self.rotate(key)
        # Contiguous Q/K/V also make the cuDNN interface predictable.
        attended = F.scaled_dot_product_attention(query.contiguous(), key.contiguous(), value.contiguous(),
                                                  is_causal=True, dropout_p=self.dropout if self.training else 0.)
        return self.projection(attended.transpose(1, 2).contiguous().reshape(batch, length, width))


class ModernBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.embedding_dim
        self.attention_norm = nn.RMSNorm(width, eps=1e-5)
        self.attention = RotaryAttention(config)
        self.feedforward_norm = nn.RMSNorm(width, eps=1e-5)
        self.gate_up = nn.Linear(width, 2 * config.feedforward_dim, bias=False)
        self.down = nn.Linear(config.feedforward_dim, width, bias=False)

    def forward(self, hidden):
        hidden = hidden + self.attention(self.attention_norm(hidden))
        gate, value = self.gate_up(self.feedforward_norm(hidden)).chunk(2, -1)
        return hidden + self.down(F.silu(gate) * value)


class ModernGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.blocks = nn.Sequential(*[ModernBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.RMSNorm(config.embedding_dim, eps=1e-5)
        self.output = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.apply(self.initialize)
        for block in self.blocks:
            nn.init.normal_(block.attention.projection.weight, std=.02 / math.sqrt(2 * config.num_layers))
            nn.init.normal_(block.down.weight, std=.02 / math.sqrt(2 * config.num_layers))

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0., std=.02)

    def forward(self, inputs, targets=None, selected_loss=False, last_only=False):
        if inputs.ndim != 2 or not 1 <= inputs.shape[1] <= self.config.context_length:
            raise ValueError("Input must be a nonempty (batch,length) tensor within the context window.")
        backend = {"cudnn": SDPBackend.CUDNN_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION}
        from contextlib import nullcontext
        context = sdpa_kernel(backend[self.config.attention_backend]) if self.config.attention_backend != "auto" else nullcontext()
        with context:
            hidden = self.final_norm(self.blocks(self.token_embedding(inputs)))
        if last_only:
            if targets is not None:
                raise ValueError("last_only is for generation, not training.")
            hidden = hidden[:, -1:, :]
        if targets is not None and selected_loss:
            # Only scored positions need a vocabulary projection. The Transformer
            # still reads the entire user/history prefix, with gradients through it.
            valid = targets != -100
            logits = self.output(hidden[valid])
            loss = F.cross_entropy(logits, targets[valid])
        else:
            logits = self.output(hidden)
            loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss
