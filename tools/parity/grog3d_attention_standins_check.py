"""Shows that the float32 stand-ins `grog3d_flow_reference.py` uses for flash_attn and xformers give the result of torch's own attention.

Licence: Grog3D (code and weights) is released for non-commercial research only (FAIR Noncommercial Research License). This script is a research tool for checking the engine against it; nothing it produces is for a hosted service.

  python -I grog3d_attention_standins_check.py

For random packed sequences (several lengths, self and cross attention, 2 to 12 heads, head widths 8 to 64) it compares, in float32 and in float64, the stand-in
`flash_attn_varlen_qkvpacked_func`, `flash_attn_varlen_kvpacked_func`, `flash_attn_varlen_func` and `xformers.ops.memory_efficient_attention` under a
`BlockDiagonalMask` with `torch.nn.functional.scaled_dot_product_attention` (the math backend, per sequence). The stand-in and torch compute softmax(QK^T / sqrt(d))V; the
check is that the packing, the cumulative lengths and the head layout are read the way the real entry points read them, and prints the largest absolute difference.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grog3d_flow_reference as ref  # noqa: E402

torch.set_grad_enabled(False)


def torch_attention(q, k, v):
    """softmax(QK^T/sqrt(d))V for (L, H, D) tensors, by torch's own scaled_dot_product_attention."""
    out = F.scaled_dot_product_attention(q.permute(1, 0, 2)[None], k.permute(1, 0, 2)[None], v.permute(1, 0, 2)[None])
    return out[0].permute(1, 0, 2)


def main():
    ref.install_flash_attn()
    ref.install_xformers()
    flash, xops = sys.modules["flash_attn"], sys.modules["xformers.ops"]
    gen = torch.Generator().manual_seed(3)
    worst = {"qkvpacked": 0.0, "kvpacked": 0.0, "varlen": 0.0, "xformers": 0.0}
    cases = 0
    for heads, dim in ((2, 8), (4, 16), (12, 64), (3, 32)):
        for lens_q, lens_kv in (([5, 9, 1, 17], [5, 9, 1, 17]), ([4, 7, 12], [11, 3, 20]), ([1], [1])):
            for dtype in (torch.float32, torch.float64):
                cases += 1
                cu_q = torch.tensor([0] + list(torch.tensor(lens_q).cumsum(0)), dtype=torch.int32)
                cu_kv = torch.tensor([0] + list(torch.tensor(lens_kv).cumsum(0)), dtype=torch.int32)
                nq, nkv = int(cu_q[-1]), int(cu_kv[-1])
                q = torch.randn(nq, heads, dim, generator=gen, dtype=dtype)
                k = torch.randn(nkv, heads, dim, generator=gen, dtype=dtype)
                v = torch.randn(nkv, heads, dim, generator=gen, dtype=dtype)
                expected = torch.cat([torch_attention(q[cu_q[i]:cu_q[i + 1]], k[cu_kv[i]:cu_kv[i + 1]], v[cu_kv[i]:cu_kv[i + 1]]) for i in range(len(lens_q))])
                got = flash.flash_attn_varlen_func(q, k, v, cu_q, cu_kv, max(lens_q), max(lens_kv))
                worst["varlen"] = max(worst["varlen"], (got - expected).abs().max().item())
                got = flash.flash_attn_varlen_kvpacked_func(q, torch.stack([k, v], 1), cu_q, cu_kv, max(lens_q), max(lens_kv))
                worst["kvpacked"] = max(worst["kvpacked"], (got - expected).abs().max().item())
                mask = xops.fmha.BlockDiagonalMask.from_seqlens(lens_q, lens_kv)
                got = xops.memory_efficient_attention(q[None], k[None], v[None], mask)[0]
                worst["xformers"] = max(worst["xformers"], (got - expected).abs().max().item())
                if lens_q == lens_kv:
                    cu = cu_q
                    expected_self = torch.cat([torch_attention(q[cu[i]:cu[i + 1]], k[cu[i]:cu[i + 1]], v[cu[i]:cu[i + 1]]) for i in range(len(lens_q))])
                    got = flash.flash_attn_varlen_qkvpacked_func(torch.stack([q, k, v], 1), cu, max(lens_q))
                    worst["qkvpacked"] = max(worst["qkvpacked"], (got - expected_self).abs().max().item())
    print(f"{cases} cases (float32 and float64): largest absolute difference from torch's scaled_dot_product_attention")
    for name, value in worst.items():
        print(f"  {name:10s} {value:.2e}")
    assert all(value < 1e-5 for value in worst.values()), "a stand-in disagrees with torch's attention"


if __name__ == "__main__":
    main()
