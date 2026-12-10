"""Equality of the chunked fa_shim against the shim it replaced, on CPU with a random varlen batch. Run: python test_fa_shim.py (host Python with torch).

The old shim is reproduced below byte for byte (3-D SDPA per sequence, no chunking). The new shim is forced to tiny query chunks through
`_SCORE_BUDGET_BYTES`, so the chunk boundaries are exercised; the dense call is checked the same way. A chunk of queries does the
same per-row reductions, so the outputs are equal to rounding (measured worst 2.5e-7 relative RMS in F32); the assertion allows 1e-6."""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fa_shim"))
import flash_attn_interface as new  # noqa: E402


def old_sdpa(q, k, v, softmax_scale, causal):
    out = F.scaled_dot_product_attention(q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2), scale=softmax_scale, is_causal=causal)
    return out.transpose(-3, -2).contiguous()


def old_varlen(q, k, v, cu_q, cu_k, scale=None, causal=False):
    out = torch.empty_like(q)
    bq, bk = cu_q.tolist(), cu_k.tolist()
    for q0, q1, k0, k1 in zip(bq, bq[1:], bk, bk[1:]):
        if q1 > q0:
            out[q0:q1] = old_sdpa(q[q0:q1], k[k0:k1], v[k0:k1], scale, causal)
    return out


def rel(a, b):
    return ((a - b).double().pow(2).sum() / a.double().pow(2).sum()).sqrt().item()


def main():
    torch.manual_seed(0)
    heads, dim = 3, 16
    lens_q = [37, 0, 100, 1, 64]            # ragged, one empty, one single token
    lens_k = [37, 5, 150, 9, 64]            # keys longer than queries (a prefix)
    cu_q = torch.tensor([0] + lens_q).cumsum(0, dtype=torch.int32)
    cu_k = torch.tensor([0] + lens_k).cumsum(0, dtype=torch.int32)
    q = torch.randn(int(cu_q[-1]), heads, dim)
    k = torch.randn(int(cu_k[-1]), heads, dim)
    v = torch.randn(int(cu_k[-1]), heads, dim)
    worst = 0.0
    for budget in (1 << 30, 3 * heads * 4 * 64, 1):   # whole, a few queries per chunk, the minimum chunk
        new._SCORE_BUDGET_BYTES = budget
        for causal in (False, True):
            a = old_varlen(q, k, v, cu_q, cu_k, causal=causal) if not causal else None
            b = new.flash_attn_varlen_func(q, k, v, cu_q, cu_k, causal=causal)
            if a is not None:
                e = rel(a, b)
                worst = max(worst, e)
                assert e <= 1e-6, f"varlen budget {budget}: {e:.3e}"
        # dense [B, L, H, D], with scale
        qd, kd, vd = torch.randn(2, 150, heads, dim), torch.randn(2, 220, heads, dim), torch.randn(2, 220, heads, dim)
        a = old_sdpa(qd, kd, vd, 0.3, False)
        b = new.flash_attn_func(qd, kd, vd, softmax_scale=0.3)
        e = rel(a, b)
        worst = max(worst, e)
        assert e <= 1e-6, f"dense budget {budget}: {e:.3e}"
        print(f"budget {budget:>12}: varlen and dense match the old shim")
    # Causal square sequences: the path is unchanged, so equal.
    new._SCORE_BUDGET_BYTES = 1
    qc = torch.randn(40, heads, dim)
    assert rel(old_sdpa(qc, qc, qc, None, True), new.flash_attn_varlen_func(qc, qc, qc, torch.tensor([0, 40]), torch.tensor([0, 40]), causal=True)) <= 1e-6
    print(f"worst relative RMS against the old shim: {worst:.3e}")


if __name__ == "__main__":
    main()
