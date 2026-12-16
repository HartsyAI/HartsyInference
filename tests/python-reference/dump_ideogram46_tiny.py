"""Tiny Ideogram 4.6 dev reference fixture for the C# parity tests (Ideogram46ParityTests).

Imports the UNMODIFIED reference package (github.com/ideogram-oss/ideogram4.6, `src/ideogram4`), builds a random tiny
`Ideogram4_6Transformer`, and drives the reference pipeline's own packing, reference encoding, schedule and Euler loop on CPU
in float32. Only the parts that need weights or a GPU are replaced: the text encoder returns saved features, the tokenizer a
fixed number of ids, and the VAE encoder saved latents.

`bitsandbytes`, `cv2` and `transformers` are imported by the pipeline module but not used here, so empty stand-in modules take
their place and the script needs only torch, safetensors, huggingface_hub, numpy and Pillow.

    python -I tests/python-reference/dump_ideogram46_tiny.py --source <clone of ideogram4.6> --out tests/HartsyInference.Diffusion.Tests/Fixtures/Ideogram46
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from PIL import Image
from safetensors.torch import save_file

EMB, HEADS, LAYERS, FFN, ADALN, LLM_DIM = 64, 2, 2, 96, 16, 24
MROPE = (6, 5, 5)
WIDTH, HEIGHT = 256, 320
T = 0.37
# One reference, then two of different shapes; the second grid must start past the first one's longer side.
REFERENCES = {"t2i": [], "one": [(256, 256)], "two": [(256, 320), (384, 256)]}
TEXT_TOKENS = {"t2i": 8, "one": 5, "two": 5}


def stand_in(name: str) -> None:
    module = types.ModuleType(name)
    module.__getattr__ = lambda attribute: MagicMock(name=attribute)  # type: ignore[method-assign]
    sys.modules[name] = module


def exact_rope(rope: torch.nn.Module, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference's MRoPE with the angle formed in float64. Output tokens sit at positions near 65536, where a float32 angle
    is only good to about 4e-3 rad; the engine forms it in double, so this is the table it has to match to the float32 floor."""
    inverse = 1.0 / (5e6 ** (torch.arange(0, rope.head_dim, 2, dtype=torch.float64, device=position_ids.device) / rope.head_dim))
    angles = position_ids.permute(2, 0, 1).double().unsqueeze(-1) * inverse
    mixed = angles[0].clone()
    for axis in (1, 2):
        slots = torch.arange(axis, rope.mrope_section[axis] * 3, 3)
        mixed[..., slots] = angles[axis][..., slots]
    table = torch.cat((mixed, mixed), dim=-1)
    return table.cos().float(), table.sin().float()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("bitsandbytes", "cv2", "transformers", "transformers.masking_utils"):
        stand_in(name)
    sys.path.insert(0, str(args.source / "src"))
    # The package's __init__ also imports the magic prompt, which needs a newer transformers; load only what is used.
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(args.source / "src" / "ideogram4")]
    sys.modules["ideogram4"] = package
    modeling = importlib.import_module("ideogram4.modeling_ideogram4_6")
    scheduler = importlib.import_module("ideogram4.scheduler")
    reference = importlib.import_module("ideogram4.pipeline_ideogram4_6")
    quantized = importlib.import_module("ideogram4.quantized_loading")

    config = modeling.Ideogram4_6Config(
        emb_dim=EMB, num_layers=LAYERS, num_heads=HEADS, intermediate_size=FFN, adanln_dim=ADALN, llm_features_dim=LLM_DIM,
        mrope_section=MROPE,
    )
    model = modeling.Ideogram4_6Transformer(config).eval()
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=gen)
            p.copy_(1.0 + 0.2 * noise if "norm" in name else 0.08 * noise)
            p.copy_(p.to(torch.bfloat16).to(torch.float32))

    pipe = object.__new__(reference.Ideogram4_6Pipeline)
    pipe.config = reference.Ideogram4_6PipelineConfig()
    pipe.conditional_transformer = model
    pipe.device, pipe.dtype = torch.device("cpu"), torch.float32
    pipe.latent_shift, pipe.latent_scale = reference.get_latent_norm()
    pipe.caption_verifier = reference.CaptionVerifier()

    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, object] = {"templates": {}, "reference_sizes": REFERENCES}
    for case, sizes in REFERENCES.items():
        latents = iter([torch.randn(1, 64, h // 8, w // 8, generator=gen) for w, h in sizes])
        encoded: list[torch.Tensor] = []

        def encoder(x: torch.Tensor) -> torch.Tensor:
            moments = next(latents)
            assert moments.shape[2:] == (x.shape[2] // 8, x.shape[3] // 8)
            encoded.append(moments[:, :32].clone())
            return moments

        def tokenizer(text: str, **_: object) -> dict[str, torch.Tensor]:
            meta["templates"][case] = text
            return {"input_ids": torch.arange(TEXT_TOKENS[case])[None]}

        pipe.autoencoder = SimpleNamespace(encoder=encoder)
        pipe.text_tokenizer = tokenizer
        images = [Image.new("RGB", size, (90, 120, 150)) for size in sizes]
        features = torch.randn(1, TEXT_TOKENS[case], LLM_DIM, generator=gen)
        noise = torch.randn(1, (HEIGHT // 16) * (WIDTH // 16), 128, generator=gen)

        with torch.no_grad():
            packed = pipe._build_inputs(["a prompt"], [images], height=HEIGHT, width=WIDTH)
            cond_len, total = packed["cond_len"], packed["position_ids"].shape[1]
            llm = torch.zeros(1, total, LLM_DIM)
            llm[:, : TEXT_TOKENS[case]] = features
            inputs = dict(
                llm_features=llm, x=torch.cat([torch.zeros(1, cond_len, 128), noise], dim=1), ref_latents=packed["ref_latents"],
                t=torch.tensor([T]), position_ids=packed["position_ids"], segment_ids=packed["segment_ids"],
                indicator=packed["indicator"],
            )
            velocity = model(**inputs)[:, cond_len:]
            released_rope = type(model.rotary_emb).forward
            type(model.rotary_emb).forward = exact_rope
            exact_velocity = model(**inputs)[:, cond_len:]
            type(model.rotary_emb).forward = released_rope
        tensors[f"{case}.features"] = features
        tensors[f"{case}.noise"] = noise
        tensors[f"{case}.velocity"] = velocity
        tensors[f"{case}.velocity_exact_rope"] = exact_velocity
        tensors[f"{case}.position_ids"] = packed["position_ids"].to(torch.int32)
        tensors[f"{case}.indicator"] = packed["indicator"].to(torch.int32)
        for i, latent in enumerate(encoded):
            tensors[f"{case}.reference_latent.{i}"] = latent
        if sizes:
            tensors[f"{case}.reference_tokens"] = packed["ref_latents"][:, TEXT_TOKENS[case] : cond_len]

        # The whole 12-step loop through the reference's own __call__, from the same saved noise.
        latents = iter([torch.cat([z, torch.zeros_like(z)], dim=1) for z in list(encoded)])
        captured: list[torch.Tensor] = []
        pipe._encode_text = lambda *_args, llm=llm: llm
        pipe._decode = lambda z, grid_h, grid_w: captured.append(z.clone()) or [Image.new("RGB", (WIDTH, HEIGHT))]
        original_randn = torch.randn
        torch.randn = lambda *a, noise=noise, **k: noise.clone()
        try:
            pipe("a prompt", reference_images=[images] if sizes else None, height=HEIGHT, width=WIDTH, snapback=False)
        finally:
            torch.randn = original_randn
        tensors[f"{case}.denoised"] = captured[0]

    for side in (1024, 2048, 4096):
        schedule = scheduler.get_schedule_for_resolution((side, side), known_mean=1.25, std=2.25, alpha=0.25)
        tensors[f"schedule.{side}"] = schedule(scheduler.make_step_intervals(12))

    # One weight in the fp8 release's layout: e4m3 with a float32 scale per row, and the bf16 weight its Fp8Linear multiplies by.
    fp8, fp8_scale = quantized.quantize_weight_to_fp8(model.layers[0].feed_forward.w2.weight)
    tensors["fp8.weight"], tensors["fp8.weight_scale"] = fp8, fp8_scale
    tensors["fp8.expected"] = fp8.to(torch.bfloat16) * fp8_scale.to(torch.bfloat16).unsqueeze(1)

    meta["snapped_sizes"] = {
        f"{w}x{h}": reference._snap_reference_size(pipe.config, (w, h))
        for w, h in ((1000, 750), (1024, 1024), (31, 500), (5000, 4000), (8192, 8192), (6000, 1001))
    }
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}, str(args.out / "weights.safetensors"))
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(args.out / "reference.safetensors"))
    source = args.source / "src" / "ideogram4"
    meta |= {
        "source": "github.com/ideogram-oss/ideogram4.6 @ 8d4685de27e2ba222dee8c757842c923f4cbb67d",
        "sha256": {f: hashlib.sha256((source / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                   for f in ("modeling_ideogram4_6.py", "pipeline_ideogram4_6.py", "scheduler.py", "latent_norm.py")},
        "torch_version": torch.__version__,
        "weights_dtype": "bfloat16 (the reference ran on these exact values, float32, CPU)",
        "timestep": T,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    for key, value in tensors.items():
        print(key, tuple(value.shape), float(value.float().abs().mean()))


if __name__ == "__main__":
    main()
