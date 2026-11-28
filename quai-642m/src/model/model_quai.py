# QuAI naming migration, 2026-10-30. See docs/ACKNOWLEDGEMENTS.md.
import math, torch, torch.nn.functional as F
from contextlib import nullcontext
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     QuAI Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class QuAIConfig(PretrainedConfig):
    model_type = "quai"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        kwargs.pop("model_type", None)  # Normalize archived metadata without changing tensors.
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", True)
        self.attention_backend = kwargs.get("attention_backend", "auto")
        self.output_attention_gate = kwargs.get("output_attention_gate", "none")
        if self.attention_backend not in {"auto", "math", "cudnn", "flash", "eager", "fa4"}:
            raise ValueError("Unknown attention backend")
        if self.output_attention_gate not in {"none", "headwise"}:
            raise ValueError("output_attention_gate must be none or headwise")
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", 'silu')
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)
        self.router_balance_strategy = kwargs.get("router_balance_strategy", "aux_loss")
        self.router_bias_update_rate = kwargs.get("router_bias_update_rate", 1e-3)
        self.router_diagnostics = kwargs.get("router_diagnostics", False)
        if self.use_moe:
            if not isinstance(self.num_experts, int) or self.num_experts < 2:
                raise ValueError("MoE requires at least two routed experts")
            if not 1 <= self.num_experts_per_tok <= self.num_experts:
                raise ValueError("num_experts_per_tok must be between one and num_experts")
            if self.moe_intermediate_size < 1 or self.router_aux_loss_coef < 0:
                raise ValueError("Invalid MoE expert width or router loss coefficient")
            if self.router_balance_strategy not in {"aux_loss", "bias"} or self.router_bias_update_rate <= 0:
                raise ValueError("Invalid router balancing strategy")

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     QuAI Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))


def causal_gqa(q, k, v, attention_mask=None, dropout_p=0., backend="auto"):
    """Native GQA with a lower-right causal mask for cached chunks.

    q/k/v are [batch, heads, tokens, dim]. A backend name is a request,
    not a claim that this PyTorch binary contains FlashAttention.
    """
    from torch.nn.attention import sdpa_kernel, SDPBackend
    b, h, q_len, dim = q.shape
    if k.shape != v.shape or k.shape[0] != b or k.shape[-1] != dim:
        raise ValueError("Attention Q/K/V dimensions disagree")
    if h % k.shape[1] or k.shape[-2] < q_len:
        raise ValueError("Invalid GQA head ratio or cached sequence length")
    k_len = k.shape[-2]
    if backend == "fa4":
        if attention_mask is not None and attention_mask.shape != (b, k_len):
            raise ValueError("attention_mask must cover all cached and current keys")
        from model.flash_backend import fa4_attention
        return fa4_attention(q, k, v, attention_mask, dropout_p)
    past = k_len - q_len
    mask = None
    causal = past == 0 and q_len > 1
    if attention_mask is not None:
        if attention_mask.shape != (b, k_len):
            raise ValueError("attention_mask must cover all cached and current keys")
        if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
            raise ValueError("attention_mask must contain only zero/one")
        mask = attention_mask.to(device=q.device, dtype=torch.bool)[:, None, None, :]
    if (past and q_len > 1) or (mask is not None and q_len > 1):
        positions = torch.arange(past, k_len, device=q.device)[:, None]
        causal_mask = positions >= torch.arange(k_len, device=q.device)[None, :]
        mask = causal_mask[None, None] if mask is None else mask & causal_mask[None, None]
        causal = False
    if backend == "eager":
        repeats = h // k.shape[1]
        k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
        scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(dim)
        if causal:
            allowed = torch.ones(q_len, k_len, device=q.device, dtype=torch.bool).tril()
            scores = scores.masked_fill(~allowed, float("-inf"))
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        probabilities = torch.nan_to_num(scores.softmax(-1)).to(q.dtype)
        return F.dropout(probabilities, p=dropout_p, training=dropout_p > 0) @ v
    backends = {"math": SDPBackend.MATH, "flash": SDPBackend.FLASH_ATTENTION,
                "cudnn": SDPBackend.CUDNN_ATTENTION}
    context = sdpa_kernel(backends[backend]) if backend != "auto" else nullcontext()
    with context:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
            dropout_p=dropout_p, is_causal=causal, enable_gqa=h != k.shape[1])

class Attention(nn.Module):
    def __init__(self, config: QuAIConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn
        self.backend = config.attention_backend if self.flash else "eager"
        self.output_gate = (nn.Linear(config.hidden_size, self.n_local_heads, bias=True)
                            if config.output_attention_gate == "headwise" else None)
        if self.output_gate is not None:
            nn.init.zeros_(self.output_gate.weight)
            nn.init.zeros_(self.output_gate.bias)

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        output = causal_gqa(xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2),
                            attention_mask, self.dropout if self.training else 0., self.backend)
        if self.output_gate is not None:
            # Warm-start variant: 2*sigmoid(0)=1, preserving the old function.
            # This scaled gate is inspired by headwise output gating, not an
            # implementation of Qwen3-Next's Gated DeltaNet architecture.
            gate = 2 * torch.sigmoid(self.output_gate(x))
            output = output * gate.transpose(1, 2).unsqueeze(-1)
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

class FeedForward(nn.Module):
    def __init__(self, config: QuAIConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class MOEFeedForward(nn.Module):
    def __init__(self, config: QuAIConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]
        if config.router_balance_strategy == "bias":
            self.register_buffer("router_bias", torch.zeros(config.num_experts, dtype=torch.float32))

    def forward(self, x, token_mask=None):
        batch_size, seq_len, hidden_dim = x.shape
        flattened = x.reshape(-1, hidden_dim)
        valid = torch.ones(flattened.shape[0], dtype=torch.bool, device=x.device) if token_mask is None else token_mask.reshape(-1).bool()
        if valid.numel() != flattened.shape[0] or not bool(valid.any()):
            raise ValueError("MoE needs a matching token mask with at least one valid token")
        positions = valid.nonzero().flatten()
        x_flat = flattened[positions]
        # Keep router probabilities in FP32 even when experts use BF16 autocast.
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(x_flat.float(), self.gate.weight.float())
            scores = logits.sigmoid() if self.config.router_balance_strategy == "bias" else logits.softmax(-1)
        selection = scores + self.router_bias if self.config.router_balance_strategy == "bias" else scores
        topk_idx = torch.topk(selection, k=self.config.num_experts_per_tok, dim=-1, sorted=False).indices
        topk_weight = scores.gather(-1, topk_idx)
        # Top-1 retains its selected affinity. Normalizing one selected value
        # would make the forward weight constant and remove its true gradient.
        # No straight-through surrogate is used. Top-2+ keeps prior behavior.
        if self.config.norm_topk_prob and self.config.num_experts_per_tok > 1:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        if self.config.router_diagnostics:
            self.last_router_indices = topk_idx.detach()
            with torch.no_grad():
                detached = scores.detach()
                probabilities = detached / detached.sum(-1, keepdim=True).clamp_min(1e-20)
                entropy = -(probabilities * probabilities.clamp_min(1e-20).log()).sum()
                self.last_router_observation = torch.stack([
                    detached.new_tensor(len(detached)), logits.detach().sum(), logits.detach().square().sum(),
                    logits.detach().abs().max(), ((detached < 1e-4) | (detached > 1-1e-4)).sum().float(),
                    detached.new_tensor(detached.numel()), entropy, topk_weight.detach().sum()])
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(dim=(0, 1))
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        self.last_router_counts = torch.bincount(topk_idx.detach().flatten(), minlength=self.config.num_experts)
        self.last_router_tokens = x_flat.shape[0]
        output = torch.zeros_like(flattened).index_copy(0, positions, y)
        return output.view(batch_size, seq_len, hidden_dim)

class QuAIBlock(nn.Module):
    def __init__(self, layer_id: int, config: QuAIConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None, return_router_aux=False):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        normalized = self.post_attention_layernorm(hidden_states)
        if isinstance(self.mlp, MOEFeedForward):
            mask = attention_mask[:, -hidden_states.shape[1]:] if attention_mask is not None else None
            hidden_states = hidden_states + self.mlp(normalized, token_mask=mask)
            auxiliary = self.mlp.aux_loss
        else:
            hidden_states = hidden_states + self.mlp(normalized)
            auxiliary = hidden_states.new_zeros(())
        return (hidden_states, present_key_value, auxiliary) if return_router_aux else (hidden_states, present_key_value)

class QuAIModel(nn.Module):
    def __init__(self, config: QuAIConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([QuAIBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        hidden_states = self.dropout(self.embed_tokens(input_ids))
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        presents, router_losses = [], []
        for layer, past_key_value in zip(self.layers, past_key_values):
            call = layer
            if getattr(self, 'activation_checkpointing', False) and torch.is_grad_enabled() and not use_cache:
                # Non-reentrant checkpointing also works with frozen embeddings (LoRA).
                def call(*args, _layer=layer, **kwargs):
                    return checkpoint(_layer, *args, use_reentrant=False, **kwargs)
            output = call(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask,
                return_router_aux=self.config.use_moe
            )
            if self.config.use_moe:
                hidden_states, present, router_loss = output
                router_losses.append(router_loss)
            else:
                hidden_states, present = output
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        # Explicit outputs keep auxiliary gradients correct through recomputation;
        # module attributes may be replaced during checkpoint backward.
        aux_loss = sum(router_losses, hidden_states.new_zeros(()))
        return hidden_states, presents, aux_loss

class QuAIForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = QuAIConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: QuAIConfig = None):
        self.config = config or QuAIConfig()
        super().__init__(self.config)
        self.model = QuAIModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight
        self.post_init()
        for layer in self.model.layers:
            gate = layer.self_attn.output_gate
            if gate is not None:
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            if labels.shape != logits.shape[:2]:
                raise ValueError("labels must match logits batch and sequence dimensions")
            # Make the objective independent of autocast's reduced-precision
            # cross-entropy dispatch. Attention/linear layers may remain BF16.
            x, y = logits[..., :-1, :].float().contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1, :] / temperature
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if top_k > 0: 
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0
                logits[mask.scatter(1, sorted_indices, mask)] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids
