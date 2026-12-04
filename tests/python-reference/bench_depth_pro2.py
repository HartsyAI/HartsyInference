"""Speed and peak-VRAM run of the official Depth Pro 2 (ml-depth-pro-2 @ aa389cbb), fp32, for comparison with the C# engine.

Not a parity dump: it writes no arrays. One size, one device, on the inputs ``prepare`` crops from a real photograph:

- image:    ``infer`` on one 1024x576 crop already on the device, result left on the device,
- image_end_to_end: the same, from decoded pixels on the host to depth and inverse depth back on the host (what an engine call covers),
- views:    ``infer`` on three 768x432 crops as one joint clip,
- buffered: ``infer_video`` (window 4, overlap 2) on 12 frames of 384x216.

Each case runs once cold (its own time, includes cuDNN and allocator warm-up), then ``--repeat`` warm times; the peak is
``torch.cuda.max_memory_allocated`` for the case, reset before it, with the model weights already resident; ``card_used_peak_mib`` is the whole card's used memory (nvidia-smi's number, other processes and the CUDA context included) polled every 20 ms, with ``card_used_before_mib`` the same just before the case. The process
wall time the engine CLI row quotes (load included) is the separate ``load_seconds`` plus the cold time.

  python bench_depth_pro2.py prepare --photo docs/Research/images/world-viewer-w-held.jpg --out <inputs>
  python bench_depth_pro2.py run --size s --device cuda --models <root>/Vision --inputs <inputs> --src <ml-depth-pro-2 checkout> --out <json>

Needs timm, safetensors, pillow and torch. ``--src`` is a checkout of the pinned commit (the sources the dump script fetches).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

COMMIT = "aa389cbb0b74341664ed663a0966c859905cd6c0"
REPO_DIR = {"s": "DepthPro2-S", "b": "DepthPro2-B", "l": "DepthPro2-L", "h": "DepthPro2-H"}


def prepare(photo: Path, out: Path) -> None:
    """Writes the three inputs as PNG crops of one photograph, identically on every run."""
    image = Image.open(photo).convert("RGB")
    width, height = image.size
    assert width >= 1024 and height >= 608, "the photograph must be at least 1024x608"
    (out / "views").mkdir(parents=True, exist_ok=True)
    (out / "pan").mkdir(parents=True, exist_ok=True)
    image.crop((0, 16, 1024, 16 + 576)).save(out / "image.png")
    for index in range(3):
        left = index * 128
        image.crop((left, 100, left + 768, 100 + 432)).save(out / "views" / f"view-{index:02d}.png")
    for index in range(12):
        left = index * 24
        image.crop((left, 200, left + 384, 200 + 216)).save(out / "pan" / f"frame-{index:03d}.png")


def load_png(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def timed(device: torch.device, body) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    body()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start


class DeviceUsedPeak:
    """Polls the card's used memory (what nvidia-smi reports for the whole card, CUDA context included) every 20 ms and keeps the peak, in MiB."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while not self._stop.is_set():
            free, total = torch.cuda.mem_get_info(self.device)
            self.peak = max(self.peak, (total - free) / 2**20)
            time.sleep(0.02)

    def __enter__(self) -> "DeviceUsedPeak":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def run(args: argparse.Namespace) -> None:
    from safetensors.torch import load_file
    import timm

    src = Path(args.src)
    sys.path.insert(0, str(src))
    # utils.py imports video and HEIF readers for file I/O only; the network never touches them.
    for module in ("av", "pillow_heif"):
        if module not in sys.modules:
            try:
                __import__(module)
            except ImportError:
                stub = types.ModuleType(module)
                stub.register_heif_opener = lambda: None
                sys.modules[module] = stub
    from depth_pro_2.model import PRESETS, DepthPro2, to_normalized_tensor

    torch.set_grad_enabled(False)
    if args.cudnn_tf32 == "off":
        torch.backends.cudnn.allow_tf32 = False  # torch's default is on for convolutions (matmul TF32 is off by default)
    device = torch.device(args.device)
    inputs = Path(args.inputs)

    load_start = time.perf_counter()
    cfg = PRESETS[f"depthpro2-{args.size}"]
    model = DepthPro2(cfg.backbone_preset, cfg.reassembled_blocks, cfg.cross_frame_blocks, cfg.dims_reassemble,
                      cfg.dim_decoder, fov=True, precision=torch.float32)
    state = load_file(f"{args.models}/{REPO_DIR[args.size]}/model.safetensors")
    state.update({f"fov.{k}": v for k, v in load_file(f"{args.models}/DepthPro2-focal/model.safetensors").items()})
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    load_seconds = time.perf_counter() - load_start

    x_image = to_normalized_tensor(load_png(inputs / "image.png"), device).unsqueeze(0)
    x_views = torch.stack([to_normalized_tensor(load_png(p), device) for p in sorted((inputs / "views").glob("*.png"))])
    frames = [to_normalized_tensor(load_png(p), device) for p in sorted((inputs / "pan").glob("*.png"))]

    rgb_image = load_png(inputs / "image.png")

    def image_end_to_end() -> None:
        # What the engine's span covers: decoded pixels on the host in, depth and inverse depth back on the host.
        pred = model.infer(to_normalized_tensor(rgb_image, device).unsqueeze(0))
        pred["depth"].cpu().numpy()
        pred["inverse_depth"].cpu().numpy()

    cases = {
        "image": lambda: model.infer(x_image),
        "image_end_to_end": image_end_to_end,
        "views": lambda: model.infer(x_views),
        "buffered": lambda: list(model.infer_video(iter(frames), window=4, overlap=2, mode="buffered")),
    }
    results: dict[str, dict] = {}
    for name, body in cases.items():
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        if device.type == "cuda":
            used_before = (torch.cuda.mem_get_info(device)[1] - torch.cuda.mem_get_info(device)[0]) / 2**20
            with DeviceUsedPeak(device) as used:
                cold = timed(device, body)
                warm = [timed(device, body) for _ in range(args.repeat)]
        else:
            cold = timed(device, body)
            warm = [timed(device, body) for _ in range(args.repeat)]
        entry = {"cold_seconds": cold, "warm_seconds": warm, "warm_median_seconds": statistics.median(warm)}
        if device.type == "cuda":
            entry["card_used_before_mib"] = used_before
            entry["card_used_peak_mib"] = used.peak
            entry["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            entry["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
        results[name] = entry
        print(name, json.dumps(entry), flush=True)

    meta = {
        "size": args.size, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "load_seconds": load_seconds, "cases": results,
        "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32},
        "versions": {"torch": torch.__version__, "timm": timm.__version__, "ml_depth_pro_2": COMMIT},
    }
    Path(args.out).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--photo", required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--size", required=True, choices=sorted(REPO_DIR))
    r.add_argument("--device", default="cuda")
    r.add_argument("--models", required=True)
    r.add_argument("--inputs", required=True)
    r.add_argument("--src", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--repeat", type=int, default=3)
    r.add_argument("--cudnn-tf32", choices=["default", "off"], default="default",
                   help="default: torch's own setting (TF32 allowed in cuDNN convolutions); off: exact F32 convolutions, as the engine runs them")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(Path(args.photo), Path(args.out))
    else:
        run(args)


if __name__ == "__main__":
    main()
