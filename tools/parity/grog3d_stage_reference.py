"""Reference run of Grog3D's two flow stages (facebookresearch/grog3d at 0522624e) on the CPU in float32: noise from torch's generator, the released sampler and the tiny flows.

Licence: Grog3D (code and weights) is released for non-commercial research only (FAIR Noncommercial Research License). This script is a research tool for checking the engine against it.

  python -I grog3d_stage_reference.py <grog3d clone> <grog3d_flow_tiny.safetensors> <out.safetensors> [seed]

Loads the tiny structure (dense) and geometry (sparse) flows of the fixture written by `grog3d_flow_reference.py tiny` (same stand-ins for flash_attn and xformers, see there),
then does what `reconstruct_single` of `grog3d/inference/pipeline.py` does around the two `sampler.sample` calls, with one scene's inputs: `torch.manual_seed(seed)`, the structure
noise `torch.randn(1, C, R, R, R)` from the global generator, the structure sample, then the geometry noise `torch.randn(N, C)` from the same generator on the cells
`geo.in.coords`, and the geometry sample. The sampler parameters are the release's (`SS_SAMPLER`, `GEO_SAMPLER`: guidance 7.5 inside (0.6, 1.0), rescale 0.7 and 0.5, rescale_t 5 and 3)
with 6 steps instead of 12 (the last ss and geo steps fall outside the guidance interval). The scene is random: cond with no null view, camera tokens, and the points packed per voxel for each lattice.

Saved tensors: `scene.cond` (V, N, C), `scene.camera_tokens` (V, C), `scene.ss.points` / `scene.ss.lengths`, `scene.geo.points` / `scene.geo.lengths`, `noise.ss`, `noise.geo`,
`ss.sample`, `geo.sample`, `geo.coords` (N, 4), and for the texture stage `tex.scene.*` (cond, camera_tokens, points, lengths), `tex.noise`, `tex.concat` (the standardised shape latent), `tex.sample`, `tex.coords`, and `params` (steps, strengths, rescales, rescale_t as a float vector: ss steps, ss strength, ss rescale, ss rescale_t, geo ...).
"""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grog3d_flow_reference as base  # noqa: E402

STEPS = 6
SS_PARAMS = {"steps": STEPS, "guidance_strength": 7.5, "guidance_rescale": 0.7, "guidance_interval": (0.6, 1.0), "rescale_t": 5.0}
GEO_PARAMS = {"steps": STEPS, "guidance_strength": 7.5, "guidance_rescale": 0.5, "guidance_interval": (0.6, 1.0), "rescale_t": 3.0}
TEX_PARAMS = {"steps": STEPS, "guidance_strength": 3.0, "guidance_rescale": 0.0, "guidance_interval": (0.6, 0.9), "rescale_t": 3.0}


def main():
    clone, flows_path, out_path, *rest = sys.argv[1:]
    seed = int(rest[0]) if rest else 11
    base.install_flash_attn()
    base.install_xformers()
    base.prepare_upstream(clone)
    from grog3d.inference import sampler
    from grog3d.models.flow import SLatFlowModel, SSFlowModel
    from trellis2_lite.modules.sparse.tensor import SparseTensor

    flows = load_file(flows_path)
    args = base.tiny_args()
    r = 4
    ss = SSFlowModel(r, 2, **args)
    geo = SLatFlowModel(r, 3, in_channels=None, **args)
    for model, prefix in ((ss, "ss.w."), (geo, "geo.w.")):
        weights = {k[len(prefix):]: v for k, v in flows.items() if k.startswith(prefix)}
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected and all("rope_phases" in k for k in missing), (missing, unexpected)
        model.eval()

    gen = torch.Generator().manual_seed(seed + 1000)
    cond, _, camera, ss_points, ss_lengths = base.scene_inputs(gen, r, 32, 16)
    cond[0, 2] = torch.randn(cond.shape[2], cond.shape[3], generator=gen)  # every view real: the sampler's null branch zeroes the whole cond
    _, _, _, geo_points, geo_lengths = base.scene_inputs(gen, r, 32, 16)
    coords3 = flows["geo.in.coords"].int()
    shared = {"cond": cond, "neg_cond": torch.zeros_like(cond), "view_counts": torch.tensor([cond.shape[1]]), "camera_tokens": camera}

    torch.manual_seed(seed)
    with torch.no_grad():
        noise_ss = torch.randn(1, ss.latent_channels, r, r, r)
        latent = sampler.sample(ss, noise_ss, SS_PARAMS, **shared, voxel_point_features=ss_points, voxel_point_lengths=ss_lengths)
        noise_geo = torch.randn(coords3.shape[0], geo.latent_channels)
        sample = sampler.sample(
            geo, SparseTensor(feats=noise_geo, coords=coords3), GEO_PARAMS, **shared, voxel_point_features=geo_points, voxel_point_lengths=geo_lengths
        )

    # the texture stage (`sample_piece` of grog3d/inference/texture.py): the tiny texture DiT on the cells `tex.in.coords`, a standardised shape latent as `concat_cond`, the scene packed
    # again for that stage, and noise from a generator of its own seeded with `seed` (upstream seeds a fresh `torch.Generator` for the texture sample). These draws follow all of the above on
    # `gen`, so the structure and geometry tensors stay what they were.
    tex = SLatFlowModel(r, 3, in_channels=6, **args)
    weights = {k[len("tex.w."):]: v for k, v in flows.items() if k.startswith("tex.w.")}
    missing, unexpected = tex.load_state_dict(weights, strict=False)
    assert not unexpected and all("rope_phases" in k for k in missing), (missing, unexpected)
    tex.eval()
    tex_cond, _, tex_camera, tex_points, tex_lengths = base.scene_inputs(gen, r, 32, 16)
    tex_cond[0, 2] = torch.randn(tex_cond.shape[2], tex_cond.shape[3], generator=gen)
    tex_coords = flows["tex.in.coords"].int()
    tex_concat = torch.randn(tex_coords.shape[0], 3, generator=gen)
    tex_shared = {"cond": tex_cond, "neg_cond": torch.zeros_like(tex_cond), "view_counts": torch.tensor([tex_cond.shape[1]]), "camera_tokens": tex_camera}
    noise_tex = torch.randn(tex_coords.shape[0], tex.latent_channels, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        tex_sample = sampler.sample(
            tex, SparseTensor(feats=noise_tex, coords=tex_coords), TEX_PARAMS, concat_cond=SparseTensor(feats=tex_concat, coords=tex_coords), **tex_shared,
            voxel_point_features=tex_points, voxel_point_lengths=tex_lengths,
        )

    result = {
        "scene.cond": cond[0], "scene.camera_tokens": camera[0], "scene.ss.points": ss_points, "scene.ss.lengths": ss_lengths[0].float(),
        "scene.geo.points": geo_points, "scene.geo.lengths": geo_lengths[0].float(), "noise.ss": noise_ss, "noise.geo": noise_geo, "ss.sample": latent,
        "geo.sample": sample.feats, "geo.coords": coords3.float(),
        "tex.scene.cond": tex_cond[0], "tex.scene.camera_tokens": tex_camera[0], "tex.scene.points": tex_points, "tex.scene.lengths": tex_lengths[0].float(), "tex.noise": noise_tex,
        "tex.concat": tex_concat, "tex.sample": tex_sample.feats, "tex.coords": tex_coords.float(),
        "params": torch.tensor(
            [STEPS, SS_PARAMS["guidance_strength"], SS_PARAMS["guidance_rescale"], SS_PARAMS["rescale_t"], GEO_PARAMS["guidance_rescale"], GEO_PARAMS["rescale_t"], seed]
        ).float(),
    }
    save_file({k: v.contiguous().float() for k, v in result.items()}, out_path)
    print("saved", out_path, len(result), "tensors")


if __name__ == "__main__":
    main()
