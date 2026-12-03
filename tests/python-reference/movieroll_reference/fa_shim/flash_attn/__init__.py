"""FlashAttention-2 stand-in for the reference runs (torch SDPA, F32 math). `flash_attn_varlen_qkvpacked_func` is what MovieRoll's token refiner calls
through `flash_attn_no_pad` with a batch of one; the dense `flash_attn_func` is not on the distilled path and raises."""
import torch
import torch.nn.functional as F


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None, dropout_p=0.0, softmax_scale=None, causal=False, deterministic=False, **_):
    """qkv [tokens, 3, H, D] packed, sequences delimited by `cu_seqlens`; returns [tokens, H, D]."""
    out = torch.empty(qkv.shape[0], qkv.shape[2], qkv.shape[3], dtype=qkv.dtype, device=qkv.device)
    bounds = cu_seqlens.tolist()
    for start, end in zip(bounds, bounds[1:]):
        if end > start:
            q, k, v = (qkv[start:end, i].transpose(0, 1) for i in range(3))  # [H, L, D]
            out[start:end] = F.scaled_dot_product_attention(q, k, v, scale=softmax_scale, is_causal=causal).transpose(0, 1)
    return out


def flash_attn_func(*_, **__):
    raise RuntimeError("flash_attn stand-in: the dense FlashAttention-2 call is not part of the reference run")
