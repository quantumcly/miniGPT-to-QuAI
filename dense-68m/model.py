"""A small, explicit decoder-only Transformer for next-character prediction."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context_length: int = 128
    embedding_dim: int = 128
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.1
    use_sdpa: bool = False

    def __post_init__(self):
        if min(self.vocab_size, self.context_length, self.embedding_dim,
               self.num_heads, self.num_layers) < 1:
            raise ValueError("Model dimensions must be positive.")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")

    def to_dict(self):
        return asdict(self)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.use_sdpa = config.use_sdpa
        self.head_dim = config.embedding_dim // config.num_heads
        # Each head's Q, K and V can read all embedding_dim input features.
        self.qkv = nn.Linear(config.embedding_dim, 3 * config.embedding_dim, bias=False)
        self.projection = nn.Linear(config.embedding_dim, config.embedding_dim, bias=False)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)
        allowed = torch.ones(config.context_length, config.context_length, dtype=torch.bool).tril()
        self.register_buffer("allowed", allowed, persistent=False)

    def forward(self, hidden):
        batch_size, length, width = hidden.shape
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)
        # (B,T,C) -> (B,H,T,D), where C = H * D.
        query, key, value = [
            item.reshape(batch_size, length, self.num_heads, self.head_dim).transpose(1, 2)
            for item in (query, key, value)
        ]
        if self.use_sdpa:
            # Same causal attention, evaluated by PyTorch's fused GPU implementation.
            attended = F.scaled_dot_product_attention(
                query, key, value, is_causal=True,
                dropout_p=self.attention_dropout.p if self.training else 0.0)
        else:
            scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(~self.allowed[:length, :length], float("-inf"))
            weights = F.softmax(scores, dim=-1)
            attended = self.attention_dropout(weights) @ value
        # (B,H,T,D) -> (B,T,C), concatenating heads rather than averaging them.
        attended = attended.transpose(1, 2).contiguous().reshape(batch_size, length, width)
        return self.output_dropout(self.projection(attended))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.embedding_dim
        self.network = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
            nn.Dropout(config.dropout),
        )

    def forward(self, hidden):
        return self.network(hidden)


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.embedding_dim)
        self.attention = CausalSelfAttention(config)
        self.feedforward_norm = nn.LayerNorm(config.embedding_dim)
        self.feedforward = FeedForward(config)

    def forward(self, hidden):
        hidden = hidden + self.attention(self.attention_norm(hidden))
        return hidden + self.feedforward(self.feedforward_norm(hidden))


class MiniGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embedding_dim)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(*[TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.embedding_dim)
        # Input embeddings and output weights are separate in this teaching model.
        self.output = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, token_ids, targets=None):
        if token_ids.ndim != 2 or token_ids.dtype != torch.long:
            raise ValueError("token_ids must be a (batch, length) torch.long tensor.")
        length = token_ids.shape[1]
        if not 1 <= length <= self.config.context_length:
            raise ValueError("Input length must be between 1 and context_length.")
        positions = torch.arange(length, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        hidden = self.blocks(self.embedding_dropout(hidden))
        logits = self.output(self.final_norm(hidden))
        loss = None
        if targets is not None:
            if targets.shape != token_ids.shape or targets.dtype != torch.long:
                raise ValueError("targets must have the same shape and dtype as token_ids.")
            loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))
        return logits, loss

    @torch.inference_mode()
    def generate(self, token_ids, max_new_tokens=200, temperature=0.8, top_k=40, generator=None):
        if self.training:
            raise RuntimeError("Call model.eval() before generating text.")
        if max_new_tokens < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Generation settings must be non-negative.")
        for _ in range(max_new_tokens):
            # Learned positions are relative to the current cropped window.
            context = token_ids[:, -self.config.context_length:]
            logits, _ = self(context)
            next_logits = logits[:, -1, :]
            if temperature == 0:
                next_id = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k:
                    threshold = next_logits.topk(min(top_k, next_logits.shape[-1])).values[:, -1:]
                    next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
                probabilities = F.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probabilities, 1, generator=generator)
            token_ids = torch.cat((token_ids, next_id), dim=1)
        return token_ids


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this project; CPU fallback is disabled.")
    return torch.device("cuda:0")
