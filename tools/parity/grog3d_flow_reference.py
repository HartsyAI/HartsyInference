"""Reference forward of Grog3D's conditioning and flow DiTs (facebookresearch/grog3d at 0522624e) on the CPU in float32.

Licence: Grog3D (code and weights) is released for non-commercial research only (FAIR Noncommercial Research License). This script is a research tool for checking the engine against it; nothing it produces is for a hosted service.

Runs the upstream modules (`grog3d.models.flow`, `camera`, `point_conditioning` and the vendored `trellis2_lite` blocks) with exactly three stand-ins, because the
released code needs a GPU and half precision (the Docker image `hartsy-ref:grog3d` would carry the real packages; it could not be built when this was run):

  * `flash_attn`: a per-sequence softmax-attention stand-in for the varlen entry points (the same contract as FlashAttention, in float32); `flex_gemm` is imported
    from tests/python-reference/trellis2_stage_parity/shims and never run;
  * `xformers.ops`: `BlockDiagonalMask.from_seqlens` and `memory_efficient_attention`, as the same per-sequence softmax attention in float32 (the sparse attention
    of `trellis2_lite` calls them);
  * one check in `trellis2_lite/modules/attention.py`, `if q.dtype not in (torch.float16, torch.bfloat16): raise`, which refuses float32. The script copies
    `trellis2_lite` to a temporary folder and deletes that check there; nothing else is changed.

  python -I grog3d_flow_reference.py tiny <grog3d clone> <out.safetensors> [seed [<out.pt>]]

With `<out.pt>` it also saves the dense flow's whole state dict with torch.save (the `.pt` layout the release flows ship in: a plain dict, the complex64 `rope_phases` buffer
included), which is the fixture `Grog3D/Fixtures/grog3d_flow_tiny.pt` of the loader tests; seed 7 gives the tensors of the committed fixtures (their order in the file may differ).

`tiny` builds the dense (SS) flow and the sparse (SLat) flow, the latter once as the geometry DiT and once as the texture DiT with `concat_cond`, at a small width and
depth with random weights (a unit-test fixture: the weights are saved under the checkpoint's key names, `ss.`, `geo.` and `tex.` prefixed, next to the inputs and the
intermediate and final tensors). `<grog3d clone>` is a checkout of facebookresearch/grog3d with its `third_party/trellis2` (a TRELLIS.2 inference subset).

Saved tensors per flow `p` in {ss, geo, tex}: `p.in.x`, `p.in.t`, `p.in.cond` (V, N, C) with one all-zero view, `p.in.camera_tokens`, `p.in.points` (P, 31),
`p.in.lengths` (R^3), `p.in.coords` (SLat), `p.in.concat` (tex), `p.ref.context` (packed context), `p.ref.state` (voxel features before the adapter),
`p.ref.residual`, `p.ref.velocity`, plus the weights as `p.w.<key>`.
"""
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

torch.set_grad_enabled(False)


def install_flash_attn():
    """A float32 per-sequence stand-in for flash_attn's varlen entry points (extra keyword arguments such as dropout_p are accepted and ignored)."""
    def attend(q, k, v):
        qh, kh, vh = (t.permute(1, 0, 2).float() for t in (q, k, v))
        scores = (qh @ kh.transpose(1, 2)) * (q.shape[-1] ** -0.5)
        return (torch.softmax(scores, dim=-1) @ vh).permute(1, 0, 2)

    def run(q, k, v, cu_q, cu_kv):
        cu_q, cu_kv = [int(x) for x in cu_q], [int(x) for x in cu_kv]
        outs = [attend(q[cu_q[i]:cu_q[i + 1]], k[cu_kv[i]:cu_kv[i + 1]], v[cu_kv[i]:cu_kv[i + 1]]) for i in range(len(cu_q) - 1)]
        return torch.cat(outs, 0).to(q.dtype)

    module = types.ModuleType("flash_attn")
    module.flash_attn_varlen_qkvpacked_func = lambda qkv, cu, mx, **kw: run(qkv[:, 0], qkv[:, 1], qkv[:, 2], cu.tolist(), cu.tolist())
    module.flash_attn_varlen_kvpacked_func = lambda q, kv, cu_q, cu_kv, mq, mk, **kw: run(q, kv[:, 0], kv[:, 1], cu_q.tolist(), cu_kv.tolist())
    module.flash_attn_varlen_func = lambda q, k, v, cu_q, cu_kv, mq, mk, **kw: run(q, k, v, cu_q.tolist(), cu_kv.tolist())
    sys.modules["flash_attn"] = module


def install_xformers():
    """A float32 stand-in for the two xformers entry points `trellis2_lite.modules.sparse.attention` calls: a block-diagonal mask from sequence lengths, and attention under it."""
    class BlockDiagonalMask:
        def __init__(self, q_lens, kv_lens):
            self.q_lens, self.kv_lens = [int(x) for x in q_lens], [int(x) for x in kv_lens]

        @staticmethod
        def from_seqlens(q_lens, kv_lens=None):
            return BlockDiagonalMask(q_lens, q_lens if kv_lens is None else kv_lens)

    def memory_efficient_attention(q, k, v, attn_bias):
        outs, qi, ki = [], 0, 0
        for lq, lk in zip(attn_bias.q_lens, attn_bias.kv_lens):
            qh, kh, vh = (t[0, a:a + n].permute(1, 0, 2).float() for t, a, n in ((q, qi, lq), (k, ki, lk), (v, ki, lk)))
            scores = (qh @ kh.transpose(1, 2)) * (q.shape[-1] ** -0.5)
            outs.append((torch.softmax(scores, dim=-1) @ vh).permute(1, 0, 2))
            qi, ki = qi + lq, ki + lk
        return torch.cat(outs, 0)[None].to(q.dtype)

    fmha = types.ModuleType("xformers.ops.fmha")
    fmha.BlockDiagonalMask = BlockDiagonalMask
    ops = types.ModuleType("xformers.ops")
    ops.fmha = fmha
    ops.memory_efficient_attention = memory_efficient_attention
    package = types.ModuleType("xformers")
    package.ops = ops
    sys.modules.update({"xformers": package, "xformers.ops": ops, "xformers.ops.fmha": fmha})


def prepare_upstream(clone):
    """Puts the grog3d package and a copy of trellis2_lite without the half-precision check on sys.path."""
    clone = Path(clone)
    work = Path(tempfile.mkdtemp(prefix="grog3d_ref_"))
    shutil.copytree(clone / "third_party" / "trellis2" / "trellis2_lite", work / "trellis2_lite")
    attention = work / "trellis2_lite" / "modules" / "attention.py"
    text = attention.read_text(encoding="utf-8")
    check = '    if q.dtype not in (torch.float16, torch.bfloat16):\n        raise ValueError(f"flash_attn needs fp16/bf16 inputs, got {q.dtype}")\n'
    assert check in text, "the dtype check this script removes was not found"
    attention.write_text(text.replace(check, ""), encoding="utf-8")
    # flex_gemm (the sparse convolution) is only imported, never run, by the blocks this script calls; the repository's stage-parity stand-in satisfies the import.
    shims = Path(__file__).resolve().parents[2] / "tests" / "python-reference" / "trellis2_stage_parity" / "shims"
    sys.path[:0] = [str(work), str(clone), str(shims)]
    return work


def tiny_args():
    return {
        "model_channels": 64, "num_blocks": 2, "num_heads": 2, "mlp_ratio": 2.0, "image_cond_channels": 32, "num_prefix_tokens": 2,
        "camera_token_channels": 16, "camera_hidden_channels": 24, "point_channels": 32, "point_heads": 2, "point_perceiver_blocks": 2,
        "point_query_frequencies": 3, "point_residual_blocks": 1, "point_conditioning_width": 16, "point_adapter_rank": 12,
    }


def randomize(model, gen):
    """Random weights with the structure (masks, positions) the model built; zero-initialised adapters would hide the branch, so they are random too."""
    for name, p in model.named_parameters():
        if name.endswith("gamma"):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
        elif p.dim() >= 2:
            p.copy_(torch.randn(p.shape, generator=gen) / np.sqrt(p.shape[1]))
        elif name.endswith("norm.weight") or "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.1 * torch.randn(p.shape, generator=gen))
        else:
            p.copy_(0.1 * torch.randn(p.shape, generator=gen))


def scene_inputs(gen, resolution, cond_channels, camera_channels, views=3, tokens=7):
    cond = torch.randn(1, views, tokens, cond_channels, generator=gen)
    cond[0, views - 1] = 0  # a null view: stays zero, gets no camera offset
    camera = torch.randn(1, views, camera_channels, generator=gen)
    cells = resolution ** 3
    lengths = torch.randint(0, 5, (1, cells), generator=gen)
    lengths[0, torch.randperm(cells, generator=gen)[: cells // 2]] = 0
    lengths[0, 0] = 3
    points = torch.randn(int(lengths.sum()), 31, generator=gen)
    return cond, torch.tensor([views]), camera, points, lengths


def run_flow(kind, model, x, t, concat, inputs):
    cond, counts, camera, points, lengths = inputs
    seen = {}
    original_view = model.view_context
    original_encode = model.point_conditioning.encode

    def view_context(*args, **kw):
        context = original_view(*args, **kw)
        seen["context"] = context.feats.clone()
        return context

    def encode(*args, **kw):
        state = original_encode(*args, **kw)
        seen["state"] = state.clone()
        return state

    model.view_context = view_context
    model.point_conditioning.encode = encode
    if kind == "ss":
        velocity = model(x, t, cond, counts, camera, points, lengths)
    else:
        velocity = model(x, t, cond, counts, camera, points, lengths, concat_cond=concat)
    model.view_context = original_view
    model.point_conditioning.encode = original_encode
    state = seen["state"].reshape(-1, seen["state"].shape[-1])
    return velocity, seen["context"], state


def main():
    mode, clone, out_path, *rest = sys.argv[1:]
    seed = int(rest[0]) if rest else 7
    pt_path = rest[1] if len(rest) > 1 else None
    install_flash_attn()
    install_xformers()
    prepare_upstream(clone)
    from grog3d.models.flow import SLatFlowModel, SSFlowModel
    from trellis2_lite.modules.sparse.tensor import SparseTensor

    assert mode == "tiny", "only the tiny mode exists so far"
    gen = torch.Generator().manual_seed(seed)
    args = tiny_args()
    result = {}

    # --- SS: dense flow over a 4^3 latent of 2 channels
    r, latent = 4, 2
    ss = SSFlowModel(r, latent, **args)
    randomize(ss, gen)
    ss.eval()
    inputs = scene_inputs(gen, r, 32, 16)
    x = torch.randn(1, latent, r, r, r, generator=gen)
    t = torch.tensor([420.0])
    velocity, context, state = run_flow("ss", ss, x, t, None, inputs)
    residual = ss.point_conditioning.residual(state[None], 0)
    if pt_path:
        torch.save(ss.state_dict(), pt_path)
        print("saved", pt_path)
    sd = {k: v for k, v in ss.state_dict().items() if "rope_phases" not in k}
    result.update({f"ss.w.{k}": v for k, v in sd.items()})
    result.update({"ss.in.x": x, "ss.in.t": t, "ss.in.cond": inputs[0][0], "ss.in.camera_tokens": inputs[2][0], "ss.in.points": inputs[3],
                   "ss.in.lengths": inputs[4][0].float(), "ss.ref.context": context, "ss.ref.state": state, "ss.ref.residual": residual[0],
                   "ss.ref.velocity": velocity})

    # --- SLat: the geometry flow (3 channels) and the texture flow (3 channels, concat_cond of the shape latent) on 20 cells of a 4^3 lattice
    cells = torch.randperm(r ** 3, generator=gen)[:20].sort().values
    coords = torch.stack([torch.zeros_like(cells), cells // (r * r), (cells // r) % r, cells % r], dim=1).int()
    for kind, in_channels in (("geo", None), ("tex", 6)):
        model = SLatFlowModel(r, 3, in_channels=in_channels, **args)
        randomize(model, gen)
        model.eval()
        inputs = scene_inputs(gen, r, 32, 16)
        feats = torch.randn(20, 3, generator=gen)
        concat_feats = torch.randn(20, 3, generator=gen)
        concat = SparseTensor(concat_feats, coords) if kind == "tex" else None
        t = torch.tensor([310.0])
        velocity, context, state = run_flow(kind, model, SparseTensor(feats, coords), t, concat, inputs)
        dense = state.reshape(r, r, r, -1)
        token_state = dense[coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()]
        residual = model.point_conditioning.residual(token_state, 0)
        result.update({f"{kind}.w.{k}": v for k, v in model.state_dict().items()})
        result.update({f"{kind}.in.x": feats, f"{kind}.in.t": t, f"{kind}.in.cond": inputs[0][0], f"{kind}.in.camera_tokens": inputs[2][0],
                       f"{kind}.in.points": inputs[3], f"{kind}.in.lengths": inputs[4][0].float(), f"{kind}.in.coords": coords.float(),
                       f"{kind}.ref.context": context, f"{kind}.ref.state": token_state, f"{kind}.ref.residual": residual,
                       f"{kind}.ref.velocity": velocity.feats})
        if kind == "tex":
            result["tex.in.concat"] = concat_feats

    save_file({k: v.contiguous().float() for k, v in result.items()}, out_path)
    print("saved", out_path, len(result), "tensors")


if __name__ == "__main__":
    main()
