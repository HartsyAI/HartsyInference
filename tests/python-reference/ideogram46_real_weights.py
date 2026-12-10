"""Ideogram 4.6 dev on the released weights: the unmodified reference transformer against the engine's saved velocities.

`weights` compares ComfyUI's INT8 file with the BF16 file, layer by layer: levels times row scale with the ConvRot rotation undone, written here
from the format's definition and not from the engine. `forward` runs the reference on the BF16 file in float32 on the CPU with one block's weights
in memory at a time; the model class and its forward are the reference's own. Needs torch and safetensors only.

    python -I ideogram46_real_weights.py weights --int8 ideogram_4.6_int8_convrot.safetensors --bf16 ideogram_4.6_bf16.safetensors
    python -I ideogram46_real_weights.py forward --source <clone of ideogram4.6> --bf16 ideogram_4.6_bf16.safetensors --dir <folder of Ideogram46RealWeightsTests>
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import types
from pathlib import Path

import torch
from safetensors import safe_open

SEED = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32) / 2


def rotation(size: int) -> torch.Tensor:
    matrix = torch.ones(1, 1)
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, SEED)
    assert matrix.shape[0] == size and torch.equal(matrix @ matrix, torch.eye(size))
    return matrix


def dequantized(file, name: str) -> torch.Tensor:
    stem = name.removesuffix(".weight")
    config = json.loads(bytes(file.get_tensor(f"{stem}.comfy_quant").tolist()).rstrip(b"\0 "))
    weight = file.get_tensor(name)
    values = weight.float() * file.get_tensor(f"{stem}.weight_scale").float().reshape(-1, 1)
    if config.get("convrot"):
        size = config["convrot_groupsize"]
        values = (values.reshape(-1, size) @ rotation(size)).reshape(weight.shape)
    return values


def weights(args: argparse.Namespace) -> None:
    worst: dict[str, float] = {}
    same = 0
    with safe_open(args.int8, "pt") as int8, safe_open(args.bf16, "pt") as bf16:
        names = set(bf16.keys())
        packed = {k for k in int8.keys() if k.endswith((".comfy_quant", ".weight_scale", "comfy_attention.config"))}
        assert set(int8.keys()) - packed == names, "the two files hold different weights"
        for name in sorted(names):
            expected = bf16.get_tensor(name)
            if int8.get_slice(name).get_dtype() != "I8":
                assert torch.equal(int8.get_tensor(name), expected), f"{name} differs"
                same += 1
                continue
            expected = expected.float()
            kind = ".".join(part for part in name.split(".") if not part.isdigit())
            worst[kind] = max(worst.get(kind, 0.0), float((dequantized(int8, name) - expected).norm() / expected.norm()))
    print(f"{same} unquantized tensors are identical")
    for kind, value in worst.items():
        print(f"{kind}: INT8 against BF16, largest relative RMS {value:.2e}")


class OneAtATime(torch.nn.Module):
    """Block `index` of the file, read into the shared block just before it runs."""

    def __init__(self, shared: list[torch.nn.Module], file, index: int) -> None:
        super().__init__()
        self.shared, self.file, self.index = shared, file, index

    def forward(self, *args, **kwargs):
        block, prefix = self.shared[0], f"layers.{self.index}."
        block.load_state_dict({k.removeprefix(prefix): self.file.get_tensor(k).float() for k in self.file.keys() if k.startswith(prefix)})
        return block(*args, **kwargs)


def forward(args: argparse.Namespace) -> None:
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(Path(args.source) / "src" / "ideogram4")]
    sys.modules["ideogram4"] = package
    modeling = importlib.import_module("ideogram4.modeling_ideogram4_6")
    sys.path.insert(0, str(Path(__file__).parent))
    exact_rope = importlib.import_module("dump_ideogram46_tiny").exact_rope
    config = modeling.Ideogram4_6Config()
    with torch.device("meta"):
        model = modeling.Ideogram4_6Transformer(config)
    layers = len(model.layers)
    block = model.layers[0].to_empty(device="cpu")
    folder = Path(args.dir)
    with safe_open(args.bf16, "pt") as file, safe_open(str(folder / "inputs.safetensors"), "pt") as inputs, torch.no_grad():
        model.layers = torch.nn.ModuleList([OneAtATime([block], file, i) for i in range(layers)])
        rest = {k: file.get_tensor(k).float() for k in file.keys() if not k.startswith("layers.")}
        missing, unexpected = model.load_state_dict(rest, strict=False, assign=True)
        assert not unexpected and all(k.startswith("layers.") for k in missing), (missing, unexpected)
        model.rotary_emb = type(model.rotary_emb)(
            head_dim=config.emb_dim // config.num_heads, base=config.rope_theta, mrope_section=config.mrope_section)
        released = type(model.rotary_emb).forward
        for case in sorted({k.split(".")[0] for k in inputs.keys()}):
            get = lambda name, case=case: inputs.get_tensor(f"{case}.{name}")
            features, noise, indicator = get("features"), get("noise"), get("indicator").long()[None]
            total, text, image = indicator.shape[1], features.shape[1], noise.shape[1]
            llm, x, refs = torch.zeros(1, total, features.shape[2]), torch.zeros(1, total, 128), torch.zeros(1, total, 512)
            llm[:, :text], x[:, -image:] = features, noise
            if f"{case}.references" in inputs.keys():
                refs[:, text : total - image] = get("references")
            velocities = {}
            for rope in ("exact angle", "released"):
                type(model.rotary_emb).forward = exact_rope if rope == "exact angle" else released
                start = time.time()
                velocities[rope] = model(
                    llm_features=llm, x=x, ref_latents=refs, t=get("timestep"), position_ids=get("positions"),
                    segment_ids=torch.ones(1, total, dtype=torch.long), indicator=indicator)[:, -image:]
                print(f"{case}: reference, {rope}, {total} tokens, {time.time() - start:.0f} s", flush=True)
            base = velocities["exact angle"]
            rel = lambda v: float((v.float() - base).norm() / base.norm())
            print(f"{case}: released angle against exact angle {rel(velocities['released']):.2e}")
            for path in sorted(folder.glob("engine_*.safetensors")):
                with safe_open(str(path), "pt") as engine:
                    print(f"{case}: {path.stem} against the reference {rel(engine.get_tensor(case + '.velocity')):.2e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("weights", "forward"))
    for name in ("int8", "bf16", "source", "dir"):
        parser.add_argument("--" + name)
    args = parser.parse_args()
    weights(args) if args.mode == "weights" else forward(args)


if __name__ == "__main__":
    main()
