"""FlashAttention-3 stand-in for the reference runs: torch SDPA with the same call shapes MovieRoll's streaming attention uses.

MovieRoll hard-requires `flash_attn_interface` (Hopper only). The parity references replace it with torch SDPA, so the reference runs on any card
and the only difference from upstream is the attention kernel. Layout is [B, L, H, D] for the dense call and packed [tokens, H, D] with cumulative
lengths for the varlen call. Both return the output alone (MovieRoll's `fa3_output` accepts a bare tensor).

Memory: every call is made on 4-D [B, H, L, D] tensors (SDPA's flash and memory-efficient kernels need four dimensions; a 3-D call falls back to the
math kernel, which builds the full [H, Lq, Lk] score matrix: 3.6 GiB for a 17-frame clip's 11,000-token window in bf16), and the queries are taken
in chunks whose score block, if a backend did fall back to the math kernel, stays under `_SCORE_BUDGET_BYTES`. A chunk of queries attends over all the
keys, so each output row is the same softmax as the unchunked call."""
import torch
import torch.nn.functional as F

# The most bytes of F32 attention scores one SDPA call may hold if it uses the math kernel: queries per call = budget / (batch * heads * keys * 4).
_SCORE_BUDGET_BYTES = 512 << 20
_MIN_QUERY_CHUNK = 64


def _sdpa(q, k, v, softmax_scale, causal):
    """Attention over [L, H, D] (one sequence) or [B, L, H, D] tensors; returns the same layout."""
    squeeze = q.dim() == 3
    if squeeze:
        q, k, v = q[None], k[None], v[None]
    # [B, L, H, D] -> [B, H, L, D]
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if causal:
        out = F.scaled_dot_product_attention(qt, kt, vt, scale=softmax_scale, is_causal=True)
    else:
        batch, heads, lq, _ = qt.shape
        lk = kt.shape[2]
        rows = max(_MIN_QUERY_CHUNK, _SCORE_BUDGET_BYTES // (batch * heads * max(lk, 1) * 4))
        if rows >= lq:
            out = F.scaled_dot_product_attention(qt, kt, vt, scale=softmax_scale)
        else:
            out = torch.empty_like(qt)
            for start in range(0, lq, rows):
                stop = min(start + rows, lq)
                out[:, :, start:stop] = F.scaled_dot_product_attention(qt[:, :, start:stop], kt, vt, scale=softmax_scale)
    out = out.transpose(1, 2).contiguous()
    return out[0] if squeeze else out


def flash_attn_func(q, k, v, softmax_scale=None, causal=False, **_):
    return _sdpa(q, k, v, softmax_scale, causal)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, softmax_scale=None, causal=False, **_):
    out = torch.empty_like(q)
    bq, bk = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for q0, q1, k0, k1 in zip(bq, bq[1:], bk, bk[1:]):
        if q1 > q0:
            out[q0:q1] = _sdpa(q[q0:q1], k[k0:k1], v[k0:k1], softmax_scale, causal)
    return out
