"""Reference of Grog3D's point side (facebookresearch/grog3d at 0522624e): `grog3d.utils.points` (unprojection, the scene cube, the per-voxel selection and the 31-channel packing), the
occupancy-to-lattice step of `grog3d.inference.pipeline.geo_tokens`, and the Euler sampler `grog3d.inference.sampler`, run on the CPU in float32/float64.

  python -I grog3d_points_reference.py points <grog3d clone> <out.safetensors> [seed]
  python -I grog3d_points_reference.py sampler <grog3d clone> <out.safetensors> [seed]

Stand-ins (the Docker image `hartsy-ref:grog3d` carries the real packages; it could not be built when this was written):
  * `grog3d.models.encoders` is replaced by a module holding only the `Geometry` dataclass (copied field for field), because the real one imports VGGT-Omega, DINOv3 and transformers;
  * `grog3d.utils._fps_C` (the vendored pytorch3d farthest-point kernel, CUDA) is a float32 torch version of the same algorithm: every cloud starts at index `start_idxs[n]`, and each
    step takes the point whose distance to the chosen set is largest, the first on a tie, -1 past a cloud's length. Random float inputs have no ties.
Nothing else is changed: `points.py` and `sampler.py` run as released.

`points` saves, for random views: the confident points and confidences (`observations`, without and with a gravity-style frame), the cube, the selection and packing at the release
constants and with the crowded-voxel (farthest-point) path forced by small constants, together with the permutations `torch.randperm` drew, which the C# port takes as input.
`sampler` saves `schedule`, one guided `velocity` and a whole `sample` for a small linear flow model, dense and sparse-shaped.
"""
import dataclasses
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

torch.set_grad_enabled(False)


def install_stand_ins(clone):
    sys.path.insert(0, str(clone))
    encoders = types.ModuleType("grog3d.models.encoders")

    @dataclasses.dataclass
    class Geometry:
        depth: torch.Tensor
        confidence: torch.Tensor
        extrinsics: torch.Tensor
        intrinsics: torch.Tensor
        camera_tokens: torch.Tensor

    encoders.Geometry = Geometry
    models = types.ModuleType("grog3d.models")
    models.__path__ = []
    sys.modules["grog3d.models"] = models
    sys.modules["grog3d.models.encoders"] = encoders

    fps = types.ModuleType("grog3d.utils._fps_C")

    def sample_farthest_points(points, lengths, counts, start_idxs, k):
        n, p, _ = points.shape
        idx = torch.full((n, k), -1, dtype=torch.int64)
        for i in range(n):
            length, want = int(lengths[i]), min(int(counts[i]), k)
            if length == 0:
                continue
            cloud = points[i, :length]
            chosen = int(start_idxs[i])
            idx[i, 0] = chosen
            nearest = torch.full((length,), float("inf"))
            for j in range(1, min(want, length)):
                nearest = torch.minimum(nearest, ((cloud - cloud[chosen]) ** 2).sum(-1))
                chosen = int(torch.argmax(nearest))
                idx[i, j] = chosen
        return idx

    fps.sample_farthest_points = sample_farthest_points
    import importlib
    importlib.import_module("grog3d.utils")
    sys.modules["grog3d.utils._fps_C"] = fps
    sys.modules["grog3d.utils"]._fps_C = fps
    return Geometry


def random_rotation(gen, scale):
    a = torch.randn(3, generator=gen, dtype=torch.float64) * scale
    zero = torch.zeros((), dtype=torch.float64)
    k = torch.stack([torch.stack([zero, -a[2], a[1]]), torch.stack([a[2], zero, -a[0]]), torch.stack([-a[1], a[0], zero])])
    return torch.linalg.matrix_exp(k)


def points_mode(clone, out, seed):
    Geometry = install_stand_ins(clone)
    from grog3d.utils import points as P

    gen = torch.Generator().manual_seed(seed)
    views, h, w = 3, 12, 14
    depth = 0.6 + 1.6 * torch.rand(views, h, w, generator=gen)
    confidence = 1.0 + torch.exp(torch.randn(views, h, w, generator=gen) * 1.4 + 0.9)
    extrinsics = torch.zeros(views, 3, 4)
    extrinsics[0, :, :3] = torch.eye(3)
    for v in range(1, views):
        extrinsics[v, :, :3] = random_rotation(gen, 0.25).float()
        extrinsics[v, :, 3] = torch.randn(3, generator=gen) * 0.3
    intrinsics = torch.zeros(views, 3, 3)
    intrinsics[:, 0, 0] = intrinsics[:, 1, 1] = 14.0 + torch.rand(views, generator=gen)
    intrinsics[:, 0, 2], intrinsics[:, 1, 2], intrinsics[:, 2, 2] = w / 2 + 0.3, h / 2 - 0.2, 1.0
    geometry = Geometry(depth, confidence, extrinsics, intrinsics, torch.zeros(views, 4))
    rgb = torch.rand(views, h, w, 3, generator=gen)
    result = {"in.depth": depth, "in.confidence": confidence, "in.extrinsics": extrinsics, "in.intrinsics": intrinsics, "in.rgb": rgb}

    frame = random_rotation(gen, 0.6).float()
    for name, f in (("plain", None), ("frame", frame)):
        pts, conf = P.observations(geometry, frame=f)
        result[f"obs.{name}.points"] = pts.float()
        result[f"obs.{name}.confidence"] = conf
    result["in.frame"] = frame
    pts, conf = P.observations(geometry)
    cube, flat = P.fit_cube(pts)
    result.update({"cube.lo": cube.lo, "cube.side": cube.side.reshape(1), "cube.points": flat})

    def pack_case(name, resolution, constants=None):
        saved = {}
        recorded = []
        original = torch.randperm
        if constants:
            for key, value in constants.items():
                saved[key] = getattr(P, key)
                setattr(P, key, value)

            def recording(n, *args, **kwargs):
                perm = original(n, *args, **kwargs)
                recorded.append(perm)
                return perm

            torch.randperm = recording
            torch.manual_seed(seed)
        try:
            flat_points, flat_conf, flat_rgb = pts.reshape(-1, 3), conf.reshape(-1), rgb.reshape(-1, 3)
            keep = P.select(flat_points, flat_conf, cube, resolution)
            features, lengths = P.pack(flat_points, flat_conf, flat_rgb, cube, resolution)
        finally:
            torch.randperm = original
            for key, value in saved.items():
                setattr(P, key, value)
        result[f"pack.{name}.keep"] = keep.float()
        result[f"pack.{name}.features"] = features
        result[f"pack.{name}.lengths"] = lengths[0].float()
        for i, perm in enumerate(recorded):
            result[f"pack.{name}.perm{i}"] = perm.float()
        print(name, "resolution", resolution, "points", int(lengths.sum()), "crowded perms", len(recorded))

    pack_case("release", 4)
    pack_case("crowded", 3, {"FPS_POINTS": 5, "MAX_POINTS_PER_VOXEL": 3, "FPS_MAX_GROUP": 40})
    save_file({k: v.contiguous() for k, v in result.items()}, out)
    print("saved", out, len(result), "tensors")


def sampler_mode(clone, out, seed):
    install_stand_ins(clone)
    import importlib

    from grog3d.inference import sampler

    gen = torch.Generator().manual_seed(seed)
    params = {"steps": 5, "guidance_strength": 4.0, "guidance_rescale": 0.6, "guidance_interval": (0.35, 0.9), "rescale_t": 3.0}
    result = {"schedule": torch.tensor(sampler.schedule(params), dtype=torch.float64)}

    class Linear(torch.nn.Module):
        """v = tanh(A x + b + s * t) mixed with the condition mean; a smooth stand-in for a flow, called as the sampler calls a model."""

        def __init__(self, channels):
            super().__init__()
            self.a = torch.randn(channels, channels, generator=gen) * 0.4
            self.b = torch.randn(channels, generator=gen) * 0.2

        def forward(self, x, t, cond, **kwargs):
            feats = x.feats if hasattr(x, "feats") else x
            moved = feats.movedim(1, -1) if feats.dim() == 5 else feats
            v = torch.tanh(moved @ self.a + self.b + (t[0] / 1000) * 0.7 + cond.mean() * 0.9)
            v = v.movedim(-1, 1) if feats.dim() == 5 else v
            return v

    dense = torch.randn(1, 3, 4, 4, 4, generator=gen)
    cond = torch.randn(1, 2, 5, 7, generator=gen)
    model = Linear(3)
    result["dense.noise"] = dense
    result["dense.cond"] = cond
    result["dense.a"], result["dense.b"] = model.a, model.b
    for t in (0.95, 0.5, 0.2):
        result[f"dense.velocity.{t}"] = sampler.velocity(model, dense, t, params, cond=cond, neg_cond=torch.zeros_like(cond))
    result["dense.sample"] = sampler.sample(model, dense, params, cond=cond, neg_cond=torch.zeros_like(cond))
    flat = torch.randn(23, 3, generator=gen)
    result["flat.noise"] = flat
    plain = dict(params, guidance_rescale=0.0)
    result["flat.sample"] = sampler.sample(model, flat, plain, cond=cond, neg_cond=torch.zeros_like(cond))
    result["flat.velocity.0.7"] = sampler.velocity(model, flat, 0.7, params, cond=cond, neg_cond=torch.zeros_like(cond))
    # the release draws the structure noise and then the geometry noise from one CPU generator seeded once (reconstruct_single)
    torch.manual_seed(5)
    result["noise.ss"] = torch.randn(1, 8, 16, 16, 16)
    result["noise.geo"] = torch.randn(37, 32)
    save_file({k: v.contiguous().float() if k != "schedule" else v.contiguous() for k, v in result.items()}, out)
    print("saved", out, len(result), "tensors")


def main():
    mode, clone, out, *rest = sys.argv[1:]
    seed = int(rest[0]) if rest else 11
    {"points": points_mode, "sampler": sampler_mode}[mode](Path(clone), out, seed)


if __name__ == "__main__":
    main()
