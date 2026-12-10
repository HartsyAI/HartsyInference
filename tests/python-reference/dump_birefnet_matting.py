"""Offline reference dump for the C# BiRefNet port: matting, general and Lucida (never imported by engine code).

Runs the upstream PyTorch model at the pinned revision and writes one safetensors file holding the input pixels,
the normalized network input, the logits, the 8-bit matte the upstream usage snippet produces, and a few stage taps.

Run with isolated mode so nothing in the working directory or the user site shadows the reference:

    python -I dump_birefnet_matting.py --code-dir <dir with birefnet_pkg/> --weights <model.safetensors> \
        --sha256 a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb --out <dir>

<code-dir>/birefnet_pkg/ must hold the pinned ``birefnet.py`` and ``BiRefNet_config.py`` (plus an empty __init__.py),
fetched from huggingface.co/ZhengPeng7/BiRefNet-matting at revision eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9.
The same file runs every v1 Swin-L checkpoint (ZhengPeng7/BiRefNet and egeorcun/lucida differ from it in comments only):

    birefnet          9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154
    birefnet-lucida   a43e3dd84cbe84db76bd2015ef8f7034c9503c50d9b56fa2155803b69bd2f408

``--size WxH`` is the network input for the checkpoints trained at another size than 1024x1024 (512x512, 2048x2048, 2560x1440, or an
arbitrary-shape checkpoint at the image's own size). The lite checkpoints need the ``birefnet.py`` of their own repo, whose configuration
names the Swin-T backbone. ``--image`` uses a photo instead of the synthetic scene. F16 checkpoints are widened to F32 first. ``--device cuda`` prints
forward times with TF32 on, at PyTorch's defaults and off, and the peak memory. Where timm or kornia is not installed, stand-ins cover the names the module imports: stochastic
depth (the identity in eval mode), weight initialisation (overwritten by the checkpoint) and the training-only Laplacian.
"""

import argparse
import hashlib
import os
import sys
import time
import types

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torchvision import transforms


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def synthetic_scene(width: int, height: int) -> np.ndarray:
    """A deterministic non-square RGB scene: a smooth background with an elliptical foreground."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    background = np.stack([
        60 + 120 * xs / width,
        90 + 80 * ys / height,
        200 - 100 * xs / width,
    ], axis=-1)
    cx, cy, rx, ry = width * 0.55, height * 0.5, width * 0.22, height * 0.36
    inside = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1.0
    foreground = np.stack([230 - 60 * ys / height, 140 + 40 * xs / width, 70 + 0 * xs], axis=-1)
    scene = np.where(inside[..., None], foreground, background)
    return np.clip(np.round(scene), 0, 255).astype(np.uint8)


def stand_in_missing_imports() -> None:
    """Registers inference-neutral stand-ins for timm.layers and kornia.filters when they are not installed."""
    from transformers import PreTrainedModel  # noqa: F401  # looks timm up when imported, so it goes before the stand-ins

    try:
        import timm.layers  # noqa: F401
    except ImportError:
        class DropPath(torch.nn.Module):
            def __init__(self, drop_prob=0.0):
                super().__init__()

            def forward(self, x):
                if self.training:
                    raise RuntimeError("the DropPath stand-in only covers eval mode")
                return x

        layers = types.ModuleType("timm.layers")
        layers.DropPath = DropPath
        layers.to_2tuple = lambda v: tuple(v) if isinstance(v, (tuple, list)) else (v, v)
        layers.trunc_normal_ = torch.nn.init.trunc_normal_
        sys.modules["timm"] = types.ModuleType("timm")
        sys.modules["timm.layers"] = layers
        print("timm is not installed: using the eval-mode stand-ins")
    try:
        import kornia.filters  # noqa: F401
    except ImportError:
        def laplacian(*_args, **_kwargs):
            raise RuntimeError("laplacian is training-only")

        filters = types.ModuleType("kornia.filters")
        filters.laplacian = laplacian
        sys.modules["kornia"] = types.ModuleType("kornia")
        sys.modules["kornia.filters"] = filters
        print("kornia is not installed: using the training-only stand-in")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--image", help="a photo to use instead of the synthetic scene")
    parser.add_argument("--size", default="1024x1024", help="network input as WIDTHxHEIGHT, both multiples of 32")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    actual = sha256_of(args.weights)
    if actual != args.sha256:
        sys.exit(f"weights sha256 {actual} does not match the pinned {args.sha256}")

    stand_in_missing_imports()
    sys.path.insert(0, args.code_dir)
    from birefnet_pkg.birefnet import BiRefNet  # the pinned upstream module

    torch.set_grad_enabled(False)
    model = BiRefNet(bb_pretrained=False)
    state = load_file(args.weights)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        sys.exit(f"state dict mismatch: missing={missing[:8]} unexpected={unexpected[:8]}")
    model = model.float().eval().to(args.device)

    if args.image:
        rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    else:
        rgb = synthetic_scene(args.width, args.height)
    image = Image.fromarray(rgb)

    taps = {}
    bb_outputs = []
    model.bb.register_forward_hook(lambda m, i, o: bb_outputs.append([t.detach().clone() for t in o]))
    model.squeeze_module.register_forward_hook(lambda m, i, o: taps.__setitem__("squeeze_out", o.detach().clone()))
    for level in (4, 3, 2, 1):
        getattr(model.decoder, f"decoder_block{level}").register_forward_hook(
            lambda m, i, o, name=f"decoder_block{level}_out": taps.__setitem__(name, o.detach().clone()))

    input_width, input_height = (int(side) for side in args.size.split("x"))
    transform_image = transforms.Compose([
        transforms.Resize((input_height, input_width)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    pixels = transform_image(image).unsqueeze(0)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    device_pixels = pixels.to(args.device)
    # (label, TF32 in matrix products and attention, TF32 in convolutions); PyTorch's defaults are off and on. The exact setting runs last and is the one written.
    settings = [("TF32 everywhere", True, True), ("PyTorch defaults", False, True), ("exact F32", False, False)] if args.device == "cuda" else [("cpu", False, False)]
    for label, matmul, convolution in settings:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, convolution
        for run in range(5 if args.device == "cuda" else 1):
            bb_outputs.clear()
            started = time.perf_counter()
            outputs = model(device_pixels)
            if args.device == "cuda":
                torch.cuda.synchronize()
            print(f"{label} forward {run}: {time.perf_counter() - started:.3f} s")
    if args.device == "cuda":
        print(f"peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
              f"reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")
    logits = (outputs[-1] if isinstance(outputs, list) else outputs).cpu()
    preds = logits.sigmoid()
    mask = transforms.ToPILImage()(preds[0].squeeze())
    mask = mask.resize(image.size)
    mask_u8 = np.asarray(mask, dtype=np.float32)

    tensors = {
        "input_rgb": torch.from_numpy(rgb.astype(np.float32)).contiguous(),
        "pixels": pixels.contiguous(),
        "logits": logits.contiguous(),
        "mask_u8": torch.from_numpy(mask_u8).contiguous(),
    }
    # The bb hook fires once for the full-resolution pass and then once for the half-resolution pass.
    for pass_name, outputs in zip(["full", "half"], bb_outputs[:2]):
        for stage, feature in enumerate(outputs):
            tensors[f"bb_{pass_name}_{stage}"] = feature.cpu().contiguous()
    for name, value in taps.items():
        tensors[name] = value.cpu().contiguous()

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "reference.safetensors")
    save_file(tensors, out_path)
    print(f"wrote {out_path} with {len(tensors)} tensors; logits range "
          f"[{float(logits.min()):.4f}, {float(logits.max()):.4f}]")


if __name__ == "__main__":
    main()
