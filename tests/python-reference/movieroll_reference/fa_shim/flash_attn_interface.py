"""FlashAttention-3 stand-in for the reference runs: torch SDPA with the same call shapes MovieRoll's streaming attention uses.

MovieRoll hard-requires `flash_attn_interface` (Hopper only). The parity references replace it with F32 math here, so the reference runs on any card
and the only difference from upstream is the attention kernel. Layout is [B, L, H, D] for the dense call and packed [tokens, H, D] with cumulative
lengths for the varlen call. Both return the output alone (MovieRoll's `fa3_output` accepts a bare tensor)."""
import torch
import torch.nn.functional as F


def _sdpa(q, k, v, softmax_scale, causal):
    # [.., L, H, D] -> [.., H, L, D]
    out = F.scaled_dot_product_attention(q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2), scale=softmax_scale, is_causal=causal)
    return out.transpose(-3, -2).contiguous()


def flash_attn_func(q, k, v, softmax_scale=None, causal=False, **_):
    return _sdpa(q, k, v, softmax_scale, causal)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, softmax_scale=None, causal=False, **_):
    out = torch.empty_like(q)
    bq, bk = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for q0, q1, k0, k1 in zip(bq, bq[1:], bk, bk[1:]):
        if q1 > q0:
            out[q0:q1] = _sdpa(q[q0:q1], k[k0:k1], v[k0:k1], softmax_scale, causal)
    return out
