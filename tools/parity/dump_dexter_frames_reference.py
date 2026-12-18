"""Offline Dexter-1 frame and fovea reference dump for HartsyInference parity. Engine code never imports or runs this.

Runs SteelmanLabs' own code, unchanged, from `dexter_model/episode.py`: `resize_native` (the uint8 frame resized to the processor's grid) and
`render_fovea` (the crop around the cursor, cut at the frame's own resolution and resized to the render size), plus `compute_fovea_origin` and
`crop_clamped` inside them. Seeded uint8 frames of several sizes (one already on its grid, one smaller than the crop window) and cursor
positions in the corners and edges; the inputs and every output are written, so a test can feed the same ones.

Upstream: github.com/SteelmanLabs/dexter-1 @ d0599e341. Run in the reference container with no network, the checkpoint and the upstream source
mounted read-only (torch, torchvision, transformers, Pillow; nothing is installed):
    docker run --rm --network none --memory 6g -v <dexter-1 repo>:/up:ro -v <checkpoint dir>:/ckpt:ro -v <out dir>:/out \
        -v <this folder>:/tools:ro hartsy-ref:tf562 python -I /tools/dump_dexter_frames_reference.py /up/src/server /ckpt /out/dexter_frames.safetensors
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
import transformers
from safetensors.torch import save_file

SERVER, CKPT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(SERVER))
torch.set_grad_enabled(False)

from dexter_model import episode  # noqa: E402

config = json.loads((CKPT / "pretrained_model" / "config.json").read_text(encoding="utf-8"))
processor = json.loads((CKPT / "processor" / "preprocessor_config.json").read_text(encoding="utf-8"))
factor = processor["patch_size"] * processor["merge_size"]
spec = episode.NativeFrameSpec(
    factor=factor, min_pixels=processor["size"]["shortest_edge"],
    max_pixels=min(processor["size"]["longest_edge"], config["max_image_pixels"]),
    fovea_crop_px=config["fovea_crop_px"], fovea_render_px=config["fovea_render_px"])
print("spec", spec, flush=True)

rng = np.random.default_rng(23)


def picture(height: int, width: int) -> torch.Tensor:
    """Smooth gradients, hard-edged blocks, fine text-like stripes and noise, as a uint8 [3, H, W] screen."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    frame = np.stack([0.5 + 0.4 * np.sin(xx / 90.0) * np.cos(yy / 70.0), 0.5 + 0.4 * np.sin((xx + yy) / 120.0),
                      0.5 + 0.4 * np.cos(xx / 40.0 - yy / 55.0)]).astype(np.float32)
    for _ in range(18):
        x0, y0 = int(rng.integers(0, max(1, width - 60))), int(rng.integers(0, max(1, height - 40)))
        frame[:, y0:y0 + int(rng.integers(10, 120)), x0:x0 + int(rng.integers(20, 200))] = rng.uniform(0.05, 0.95, (3, 1, 1))
    stripes = ((np.arange(width) // 2) % 2).astype(np.float32)[None, None, :] * 0.5
    frame[:, height // 3:height // 3 + 24, :] = np.broadcast_to(stripes, (3, 24, width))
    frame = np.clip(frame + rng.normal(0, 0.03, frame.shape), 0.0, 1.0)
    return torch.from_numpy((frame * 255.0).round().astype(np.uint8))


native_1080 = episode.native_grid(1920, 1080, spec.grid)
sizes = {"hd": (1080, 1920), "laptop": (768, 1366), "qhd": (1440, 2560), "ongrid": (native_1080[1], native_1080[0]), "tiny": (150, 200)}
cursors = [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (0.02, 0.98), (0.9, 0.1), (0.333, 0.667)]
tensors, cases = {}, []
for name, (height, width) in sizes.items():
    frame = picture(height, width)
    resized = episode.resize_native(frame, spec)
    tensors[f"{name}.frame"] = frame.clone()
    tensors[f"{name}.resized"] = resized.clone().contiguous()
    case = {"name": name, "height": height, "width": width, "resized": [int(resized.shape[-2]), int(resized.shape[-1])], "fovea": []}
    for index, (x, y) in enumerate(cursors):
        cursor = torch.tensor([x, y], dtype=torch.float32)
        fovea = episode.render_fovea(frame, cursor, spec)
        tensors[f"{name}.fovea{index}"] = fovea.image.contiguous()
        tensors[f"{name}.box{index}"] = fovea.box.to(torch.float32).contiguous()
        case["fovea"].append([x, y])
    cases.append(case)
    print(name, (height, width), "->", tuple(resized.shape[-2:]), flush=True)
meta = {"torch": torch.__version__, "torchvision": torchvision.__version__, "transformers": transformers.__version__,
        "spec": json.dumps({"factor": spec.factor, "min_pixels": spec.min_pixels, "max_pixels": spec.max_pixels,
                            "fovea_crop_px": spec.fovea_crop_px, "fovea_render_px": spec.fovea_render_px}),
        "cases": json.dumps(cases)}
save_file(tensors, str(OUT), metadata=meta)
print("wrote", OUT)
