"""Optional official CuTe FlashAttention-4 adapter, imported only on request."""
import torch


def validate_right_padding(mask, query_length, key_length):
    """A causal full-sequence pass never exposes right padding to valid queries."""
    if mask.ndim != 2 or mask.shape[1] != key_length or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("FA4 expects a binary [batch, key_length] padding mask")
    if bool((mask == 1).all()):
        return
    if query_length != key_length or bool((mask[:, 1:].int() > mask[:, :-1].int()).any()) or not bool(mask[:, 0].all()):
        raise ValueError("FA4 supports only full-sequence contiguous right padding; use math/cuDNN otherwise")


def fa4_attention(q, k, v, attention_mask=None, dropout_p=0.):
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("FA4 SM120 backward is not deterministic; use the math backend")
    if not q.is_cuda or q.dtype not in {torch.float16, torch.bfloat16}:
        raise ValueError("FA4 requires CUDA FP16/BF16 Q/K/V")
    if dropout_p:
        raise ValueError("This FA4 adapter does not support attention dropout")
    if attention_mask is not None:
        validate_right_padding(attention_mask, q.shape[2], k.shape[2])
    try:
        from flash_attn.cute import flash_attn_func
    except ImportError as exc:
        raise RuntimeError("FA4 dependencies unavailable; use the isolated .venv-fa4 environment or select cudnn/math") from exc
    # Official FA4 uses [B,T,H,D] and bottom-right causal alignment, including
    # cached q_len < kv_len. Do not expand GQA heads or change the softmax scale.
    # For a full pass, padded keys occur strictly after every valid query. The
    # causal mask already excludes them. Padding-query outputs are discarded by
    # label masks and MoE routing masks, including during recomputation.
    result = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True)
    # The pinned beta returns (output, LSE); other releases return output alone.
    result = result[0] if isinstance(result, tuple) else result
    return result.transpose(1, 2)
