"""Reference ("oracle") dump for Depth Anything 3 single-view models (DA3MONO-LARGE and DA3METRIC-LARGE: plain DINOv2 ViT-L + DPT head with a sky decoder), fp32 on CPU.

Runs the OFFICIAL model code (ByteDance-Seed/Depth-Anything-3, pinned commit below) and writes one .npy per array (a folder): the normalized inputs, the embedding, block
outputs, the four final-normed backbone taps, the head internals (projections, resize layers, fusion paths, the shared output_conv1 features, the depth and sky logits),
the head's raw depth and sky (BEFORE the sky fill), and the net's final depth (AFTER the fill). It also applies upstream's `apply_metric_scaling` to the raw depth for a chosen
focal length, so the metric conversion (depth * focal / 300) has an official value too. Each image runs on its own (batch of one): the sky fill's percentile is taken over the
whole batch tensor, so images that are not views of one scene must not share a batch.

Source: clone https://github.com/ByteDance-Seed/Depth-Anything-3, `git checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` into an EMPTY directory and pass it as --src (it is
treated as untrusted data and is never used as the working directory). The shims, loader and input conventions are those of dump_depth_anything3.py, imported from it.

    python -I tests/python-reference/dump_depth_anything3_single.py --src <clone> \
        --weights <models>/Vision/DA3-MONO-LARGE/model.safetensors \
        --image docs/Research/images/world-viewer-w-held.jpg \
        --out <models>/Vision/DA3-MONO-LARGE/reference

The sky fill samples at random when more than 100,000 pixels are non-sky, so every case here is 252 x 336 (84,672 pixels) and the fill is deterministic.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

H, W = 252, 336  # multiples of 14 -> patch grid 18 x 24; under 100,000 pixels so the upstream sky fill is deterministic
FOCAL_PX = 420.0  # the focal length (pixels at H x W) the metric scaling is dumped for


def load_base():
    path = Path(__file__).with_name("dump_depth_anything3.py")
    spec = importlib.util.spec_from_file_location("dump_depth_anything3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SingleRecorder:
    BLOCKS = (0, 11, 23)

    def __init__(self, net, np32):
        self.net, self.np32 = net, np32
        self.store: dict[str, np.ndarray] = {}
        self.head_raw: dict[str, np.ndarray] = {}
        self._install()

    def reset(self):
        self.store.clear()
        self.head_raw.clear()

    def _put(self, key, t):
        self.store[key] = self.np32(t)

    def _install(self):
        net = self.net
        pre = net.backbone.pretrained
        orig_prepare = pre.prepare_tokens_with_masks

        def prepare(x, *a, **k):
            out = orig_prepare(x, *a, **k)
            self._put("embed", out[0])
            return out

        pre.prepare_tokens_with_masks = prepare
        for k in self.BLOCKS:
            pre.blocks[k].register_forward_hook(lambda mod, inp, out, k=k: self._put(f"blk{k}", out.reshape(1, -1, out.shape[-1])))

        def bb_hook(mod, inp, out):
            feats, _aux = out
            for i, (f, _c) in enumerate(feats):
                self._put(f"tap{i}_feat", f[0])  # [S, N, C], final-normed patch tokens

        net.backbone.register_forward_hook(bb_hook)

        head = net.head
        for i, m in enumerate(head.projects):
            m.register_forward_hook(lambda m, ii, o, i=i: self._put(f"head_proj{i}", o))
        for i, m in enumerate(head.resize_layers):
            m.register_forward_hook(lambda m, ii, o, i=i: self._put(f"head_resize{i}", o))
        for i in range(1, 5):
            getattr(head.scratch, f"layer{i}_rn").register_forward_hook(lambda m, ii, o, i=i: self._put(f"head_layer{i}_rn", o))
            getattr(head.scratch, f"refinenet{i}").register_forward_hook(lambda m, ii, o, i=i: self._put(f"head_path_{i}", o))
        head.scratch.output_conv1.register_forward_hook(lambda m, i, o: self._put("head_out_conv1", o))
        head.scratch.output_conv2.register_forward_hook(lambda m, i, o: self._put("head_main_logits", o))
        head.scratch.sky_output_conv2.register_forward_hook(lambda m, i, o: self._put("head_sky_logits", o))

        def head_hook(mod, inp, out):
            for k, v in out.items():
                self.head_raw[k] = self.np32(v)

        head.register_forward_hook(head_hook)


def make_inputs(base, image_path: Path):
    """Two natural views of the photo (the first crop and the mirrored third), each resized with PIL BICUBIC to W x H and normalized."""
    views = base.make_views(image_path)
    cases = {}
    for name, key in (("A", "v1"), ("B", "v3")):
        im = views[key].resize((W, H), Image.BICUBIC)
        u8 = np.asarray(im, dtype=np.uint8)
        x = (u8.astype(np.float32) / np.float32(255.0) - base.MEAN) / base.STD
        cases[name] = (u8, np.ascontiguousarray(x.transpose(2, 0, 1)).astype(np.float32))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    base = load_base()
    src = Path(args.src).resolve() / "src"
    weights = Path(args.weights)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    stubbed = base.install_shims()
    sys.path.insert(0, str(src))
    net, info = base.load_net(weights, weights.parent / "config.json")
    print(f"loaded {info['n_tensors']} tensors, unexpected={info['unexpected']}", flush=True)
    assert next(net.parameters()).dtype == torch.float32 and not net.training
    rec = SingleRecorder(net, base.np32)
    alignment = importlib.import_module("depth_anything_3.utils.alignment")

    out: dict[str, np.ndarray] = {}
    summary = []
    for name, (u8, x) in make_inputs(base, Path(args.image)).items():
        Image.fromarray(u8).save(out_dir / f"input_{name}.png")
        rec.reset()
        t0 = time.time()
        res = net(torch.from_numpy(x)[None, None])  # [B=1, S=1, 3, H, W]
        dt = time.time() - t0
        P = f"{name}_"
        out[P + "input"] = x[None].copy()
        for k in range(4):
            out[P + f"tap{k}_feat"] = rec.store[f"tap{k}_feat"]
        for k in SingleRecorder.BLOCKS:
            out[P + f"blk{k}"] = rec.store[f"blk{k}"]
        out[P + "embed"] = rec.store["embed"]
        for k in range(4):
            out[P + f"head_proj{k}"] = rec.store[f"head_proj{k}"]
            out[P + f"head_resize{k}"] = rec.store[f"head_resize{k}"]
            out[P + f"head_layer{k + 1}_rn"] = rec.store[f"head_layer{k + 1}_rn"]
            out[P + f"head_path_{k + 1}"] = rec.store[f"head_path_{k + 1}"]
        for k in ("head_out_conv1", "head_main_logits", "head_sky_logits"):
            out[P + k] = rec.store[k]
        raw_depth, raw_sky = rec.head_raw["depth"][0], rec.head_raw["sky"][0]   # [S, H, W] before the sky fill
        out[P + "depth_raw"] = raw_depth
        out[P + "sky"] = raw_sky
        out[P + "depth_filled"] = base.np32(res.depth[0])
        intrinsics = torch.zeros(1, 1, 3, 3)
        intrinsics[..., 0, 0] = intrinsics[..., 1, 1] = FOCAL_PX
        intrinsics[..., 0, 2], intrinsics[..., 1, 2], intrinsics[..., 2, 2] = W / 2, H / 2, 1.0
        out[P + "metric_depth_raw"] = base.np32(alignment.apply_metric_scaling(torch.from_numpy(raw_depth)[None], intrinsics, 300.0)[0])
        sky_px = int((raw_sky >= 0.3).sum())
        non_sky = int((raw_sky < 0.3).sum())
        summary.append(f"{name}: time={dt:.1f}s depth raw min/max/mean={raw_depth.min():.4f}/{raw_depth.max():.4f}/{raw_depth.mean():.4f} "
                       f"sky>=0.3: {sky_px} px, non-sky: {non_sky} px, sky max={raw_sky.max():.3f}, fill ran={sky_px > 10 and non_sky > 10}")
        print(summary[-1], flush=True)

    out["meta_commit"] = np.array(base.COMMIT)
    out["meta_torch"] = np.array(torch.__version__)
    out["meta_hw"] = np.array([H, W], dtype=np.int64)
    out["meta_out_layers"] = np.array([4, 11, 17, 23], dtype=np.int64)
    out["meta_focal_px"] = np.array(FOCAL_PX, dtype=np.float32)
    out["meta_input_mean"], out["meta_input_std"] = base.MEAN, base.STD
    total = 0
    for key, array in out.items():
        np.save(out_dir / f"{key}.npy", array)
        total += array.nbytes
    print(f"wrote {len(out)} .npy files ({total / 1e6:.1f} MB) to {out_dir}", flush=True)

    lines = [
        f"Depth Anything 3 single-view ({weights.parent.name}) reference dump, fp32 CPU, official code.",
        f"Official repo: github.com/ByteDance-Seed/Depth-Anything-3 @ {base.COMMIT}",
        f"Weights: {weights.name} sha256={base.sha256(weights)}",
        f"torch {torch.__version__}, python {sys.version.split()[0]}, threads={args.threads}, default dtype float32, no autocast",
        f"Shims (script-local sys.modules stubs): {', '.join(stubbed)} (no numerics involved)",
        f"Input size: H={H} W={W} (patch grid 18x24, under 100,000 pixels so the upstream sky fill is deterministic). Images resized with PIL BICUBIC from",
        f"{Path(args.image).name}; the dump stores the final tensors (uint8/255 - mean)/std, layout [1,3,H,W]. A = crop x=200 (rows 40..515), B = crop x=80 mirrored.",
        "Each image runs alone (batch of one). Keys per case <A|B>_: input [1,3,H,W]; embed [1,433,1024]; blk{0,11,23} [1,433,1024]; tap{0..3}_feat [1,432,1024] (blocks",
        "4,11,17,23, final-normed patch tokens); head_proj{i}, head_resize{i}, head_layer{1..4}_rn, head_path_{1..4}, head_out_conv1 [1,128,H,W],",
        "head_main_logits [1,1,H,W], head_sky_logits [1,1,H,W]; depth_raw / sky [1,H,W] = the head's exp depth and ReLU sky logit BEFORE the sky fill;",
        "depth_filled [1,H,W] = the net's final depth AFTER the fill; metric_depth_raw = apply_metric_scaling(depth_raw, K, 300) for fx=fy=meta_focal_px.",
        "", "Cases:", *[f"  {s}" for s in summary], "", "Shapes (one <key>.npy each):",
    ]
    for key in sorted(out):
        lines.append(f"  {key}: {tuple(out[key].shape)} {out[key].dtype}")
    (out_dir / "README.txt").write_text("\n".join(lines) + "\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
