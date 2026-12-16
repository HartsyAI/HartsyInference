"""Ideogram 4.6 dev on the released weights: the unmodified reference transformer against the engine's saved velocities.

`weights` compares ComfyUI's INT8 file with the BF16 file, layer by layer: levels times row scale with the ConvRot rotation undone, written here
from the format's definition and not from the engine. `forward` runs the reference on the BF16 file in float32 on the CPU with one block's weights
in memory at a time; the model class and its forward are the reference's own. `encoders` checks the inputs that comparison takes from the engine:
the reference tokens against the reference's autoencoder, and the text features against a plain float32 Qwen3 decoder written here from the model's
definition, on the same INT8 text encoder file dequantized (the reference's own text path needs a newer transformers). `sample` makes a whole edit
with the reference's schedule, transformer and autoencoder from the noise the engine used, and compares the pictures; give it `--bf16`, or `--int8` to
run the reference on the INT8 file's weights in float32. Needs torch and safetensors;
`encoders` also needs transformers' Qwen2 tokenizer, `sample` Pillow.

    python -I ideogram46_real_weights.py weights --int8 ideogram_4.6_int8_convrot.safetensors --bf16 ideogram_4.6_bf16.safetensors
    python -I ideogram46_real_weights.py forward --source <clone of ideogram4.6> --bf16 ideogram_4.6_bf16.safetensors --dir <folder of Ideogram46RealWeightsTests>
    python -I ideogram46_real_weights.py encoders --source <clone> --vae flux2-vae.safetensors --rgb <the test's RGB file> --text qwen3vl_8b_int8_convrot.safetensors --tokenizer <folder> --dir <folder>
    python -I ideogram46_real_weights.py sample --source <clone> --bf16 ideogram_4.6_bf16.safetensors --vae flux2-vae.safetensors --rgb <the test's RGB file> --dir <folder> --case edit
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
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


def dequantized(file, name: str, device: str = "cpu") -> torch.Tensor:
    stem = name.removesuffix(".weight")
    config = json.loads(bytes(file.get_tensor(f"{stem}.comfy_quant").tolist()).rstrip(b"\0 "))
    weight = file.get_tensor(name).to(device)
    values = weight.float() * file.get_tensor(f"{stem}.weight_scale").to(device).float().reshape(-1, 1)
    if config.get("convrot"):
        size = config["convrot_groupsize"]
        values = (values.reshape(-1, size) @ rotation(size).to(device)).reshape(weight.shape)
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


class Int8Weights:
    """The INT8 file read as if it were the BF16 one, so the reference can run on the weights the engine ran on."""

    def __init__(self, file, device: str) -> None:
        self.file, self.device = file, device
        self.names = [k for k in file.keys() if not k.endswith((".comfy_quant", ".weight_scale", "comfy_attention.config"))]

    def keys(self) -> list[str]:
        return self.names

    def get_tensor(self, name: str) -> torch.Tensor:
        return dequantized(self.file, name, self.device) if self.file.get_slice(name).get_dtype() == "I8" else self.file.get_tensor(name)


class OneAtATime(torch.nn.Module):
    """Block `index` of the file, read into the shared block just before it runs."""

    def __init__(self, shared: list[torch.nn.Module], file, index: int) -> None:
        super().__init__()
        self.shared, self.file, self.index = shared, file, index

    def forward(self, *args, **kwargs):
        block, prefix = self.shared[0], f"layers.{self.index}."
        block.load_state_dict({k.removeprefix(prefix): self.file.get_tensor(k).float() for k in self.file.keys() if k.startswith(prefix)})
        return block(*args, **kwargs)


def load_transformer(source: str, file, device: str) -> torch.nn.Module:
    reference_package(source)
    modeling = importlib.import_module("ideogram4.modeling_ideogram4_6")
    config = modeling.Ideogram4_6Config()
    with torch.device("meta"):
        model = modeling.Ideogram4_6Transformer(config)
    layers = len(model.layers)
    block = model.layers[0].to_empty(device=device)
    model.layers = torch.nn.ModuleList([OneAtATime([block], file, i) for i in range(layers)])
    rest = {k: file.get_tensor(k).to(device).float() for k in file.keys() if not k.startswith("layers.")}
    missing, unexpected = model.load_state_dict(rest, strict=False, assign=True)
    assert not unexpected and all(k.startswith("layers.") for k in missing), (missing, unexpected)
    model.rotary_emb = type(model.rotary_emb)(
        head_dim=config.emb_dim // config.num_heads, base=config.rope_theta, mrope_section=config.mrope_section).to(device)
    return model


def forward(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    exact_rope = importlib.import_module("dump_ideogram46_tiny").exact_rope
    folder = Path(args.dir)
    with safe_open(args.bf16, "pt") as file, safe_open(str(folder / "inputs.safetensors"), "pt") as inputs, torch.no_grad():
        model = load_transformer(args.source, file, args.device)
        released = type(model.rotary_emb).forward
        for case in sorted({k.split(".")[0] for k in inputs.keys()}):
            get = lambda name, case=case: inputs.get_tensor(f"{case}.{name}").to(args.device)
            features, noise, indicator = get("features"), get("noise"), get("indicator").long()[None]
            assert features.count_nonzero(), f"{case}: the saved text features are all zero"
            total, text, image = indicator.shape[1], features.shape[1], noise.shape[1]
            llm, x, refs = (torch.zeros(1, total, width, device=args.device) for width in (features.shape[2], 128, 512))
            llm[:, :text], x[:, -image:] = features, noise
            if f"{case}.references" in inputs.keys():
                refs[:, text : total - image] = get("references")
            velocities = {}
            for rope in ("exact angle", "released"):
                type(model.rotary_emb).forward = exact_rope if rope == "exact angle" else released
                start = time.time()
                velocities[rope] = model(
                    llm_features=llm, x=x, ref_latents=refs, t=get("timestep"), position_ids=get("positions"),
                    segment_ids=torch.ones_like(indicator), indicator=indicator)[:, -image:].cpu()
                print(f"{case}: reference, {rope}, {total} tokens, {time.time() - start:.0f} s", flush=True)
            base = velocities["exact angle"]
            rel = lambda v: float((v.float() - base).norm() / base.norm())
            print(f"{case}: released angle against exact angle {rel(velocities['released']):.2e}")
            for path in sorted(folder.glob("engine_*.safetensors")):
                with safe_open(str(path), "pt") as engine:
                    print(f"{case}: {path.stem} against the reference {rel(engine.get_tensor(case + '.velocity')):.2e}", flush=True)


AE_CHANNELS = 32
PROMPTS = {
    "t2i": "A red fox standing in fresh snow at dawn, photograph.",
    "edit": "Change the horse from brown to white. Keep everything else the same.",
    "two": "The astronaut on the horse from image 1 riding along the shore of the lake from image 2, as a photograph.",
}
TAPS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)


def relative(ours: torch.Tensor, expected: torch.Tensor) -> float:
    return float((ours.double() - expected.double()).norm() / expected.double().norm())


def source_images(path: str) -> torch.Tensor:
    """The two square images of the test's RGB file."""
    data = torch.frombuffer(bytearray(Path(path).read_bytes()), dtype=torch.uint8)
    side = math.isqrt(data.numel() // 6)
    return data.view(2, side, side, 3)


def reference_package(source: str) -> None:
    package = types.ModuleType("ideogram4")
    package.__path__ = [str(Path(source) / "src" / "ideogram4")]
    sys.modules["ideogram4"] = package


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


def text_features(file, tokens: list[int]) -> torch.Tensor:
    """Outputs of the 13 tapped Qwen3-VL-8B layers for a text-only prompt, interleaved per channel as the reference's `_encode_text` does."""
    heads, shared, size, count = 32, 4, 128, len(tokens)
    keys = set(file.keys())

    def get(name: str) -> torch.Tensor:
        return dequantized(file, name) if name.removesuffix(".weight") + ".comfy_quant" in keys else file.get_tensor(name).float()

    hidden = get("model.embed_tokens.weight")[tokens]
    # The three M-RoPE axes carry the same position for text, so the interleaving drops out.
    angles = torch.outer(torch.arange(count).double(), 5e6 ** (-torch.arange(0, size, 2).double() / size))
    cos, sin = (torch.cat((f(angles),) * 2, dim=-1).float() for f in (torch.cos, torch.sin))
    taps = []
    for layer in range(36):
        w = lambda name, layer=layer: get(f"model.layers.{layer}.{name}.weight")
        x = rms_norm(hidden, w("input_layernorm"))
        q = rotate(rms_norm((x @ w("self_attn.q_proj").T).view(count, heads, size), w("self_attn.q_norm")).transpose(0, 1), cos, sin)
        k = rotate(rms_norm((x @ w("self_attn.k_proj").T).view(count, -1, size), w("self_attn.k_norm")).transpose(0, 1), cos, sin)
        v = (x @ w("self_attn.v_proj").T).view(count, -1, size).transpose(0, 1)
        k, v = (t.repeat_interleave(shared, dim=0) for t in (k, v))
        scores = (q @ k.transpose(1, 2)) / size**0.5 + torch.full((count, count), float("-inf")).triu(1)
        hidden = hidden + (scores.softmax(-1) @ v).transpose(0, 1).reshape(count, -1) @ w("self_attn.o_proj").T
        x = rms_norm(hidden, w("post_attention_layernorm"))
        hidden = hidden + (torch.nn.functional.silu(x @ w("mlp.gate_proj").T) * (x @ w("mlp.up_proj").T)) @ w("mlp.down_proj").T
        if layer in TAPS:
            taps.append(hidden)
    return torch.stack(taps, dim=-1).reshape(1, count, -1)


def load_autoencoder(args: argparse.Namespace):
    reference_package(args.source)
    autoencoder = importlib.import_module("ideogram4.autoencoder")
    ae = autoencoder.AutoEncoder(autoencoder.AutoEncoderParams())
    with safe_open(args.vae, "pt") as file:
        state = {k: file.get_tensor(k) for k in file.keys()}
    if any(k.startswith("encoder.down_blocks.") for k in state):
        state = autoencoder.convert_diffusers_state_dict(state)
    missing, _ = ae.load_state_dict(state, strict=False)
    assert not [k for k in missing if k.startswith(("encoder.", "decoder."))], missing
    return (ae.float().eval(), *importlib.import_module("ideogram4.latent_norm").get_latent_norm())


def sample(args: argparse.Namespace) -> None:
    from PIL import Image

    folder, case = Path(args.dir), args.case
    sources = source_images(args.rgb)
    side = sources.shape[1]
    ae, shift, scale = load_autoencoder(args)
    scheduler = importlib.import_module("ideogram4.scheduler")
    weights = "int8" if args.int8 else "bf16"
    with safe_open(args.int8 or args.bf16, "pt") as file, safe_open(str(folder / "inputs.safetensors"), "pt") as inputs, torch.no_grad():
        model = load_transformer(args.source, Int8Weights(file, args.device) if args.int8 else file, args.device)
        get = lambda name: inputs.get_tensor(f"{case}.{name}").to(args.device)
        features, z, indicator = get("features"), get("noise"), get("indicator").long()[None]
        total, text, image = indicator.shape[1], features.shape[1], z.shape[1]
        llm, refs = (torch.zeros(1, total, width, device=args.device) for width in (features.shape[2], 512))
        llm[:, :text] = features
        if f"{case}.references" in inputs.keys():
            refs[:, text : total - image] = get("references")
        # The loop and the decode of the reference's `__call__` and `_decode`, with its own schedule and its default sampler.
        schedule = scheduler.get_schedule_for_resolution((side, side), known_mean=1.25, std=2.25, alpha=0.25)
        steps = scheduler.make_step_intervals(12)
        for i in range(11, -1, -1):
            start, t, s = time.time(), float(schedule(steps[i + 1].unsqueeze(0))), float(schedule(steps[i].unsqueeze(0)))
            x = torch.cat((torch.zeros(1, total - image, 128, device=args.device), z), dim=1)
            z = z + (s - t) * model(
                llm_features=llm, x=x, ref_latents=refs, t=torch.tensor([t], device=args.device), position_ids=get("positions"),
                segment_ids=torch.ones_like(indicator), indicator=indicator)[:, -image:]
            print(f"{case}: step {12 - i}, t {t:.4f} to {s:.4f}, {time.time() - start:.0f} s", flush=True)
        grid, z = side // 16, z.cpu()
        latent = (z * scale + shift).view(1, grid, grid, 2, 2, AE_CHANNELS).permute(0, 5, 1, 3, 2, 4).reshape(1, AE_CHANNELS, grid * 2, grid * 2)
        expected = ((ae.decoder(latent).clamp(-1.0, 1.0) + 1.0) * 127.5).round()[0].permute(1, 2, 0)
    source = sources[0].float()
    own = f"reference_{weights}"
    pictures = {own: expected}
    for path in sorted(folder.glob("engine_*.safetensors")):
        with safe_open(str(path), "pt") as engine:
            if f"{case}.image" in engine.keys():
                pictures[path.stem] = engine.get_tensor(f"{case}.image")
    for name, picture in pictures.items():
        Image.fromarray(picture.to(torch.uint8).numpy()).save(folder / f"{case}_{name}.png")
        error = float((picture - expected).pow(2).mean())
        against = "" if name == own else f", PSNR against {own} {10 * math.log10(255**2 / error):.1f} dB"
        print(f"{case}: {name}, mean change from the source {float((picture - source).abs().mean()):.2f} levels{against}", flush=True)


def encoders(args: argparse.Namespace) -> None:
    from transformers import Qwen2Tokenizer

    ae, shift, scale = load_autoencoder(args)
    with safe_open(str(Path(args.dir) / "inputs.safetensors"), "pt") as inputs, torch.no_grad():
        rgb = source_images(args.rgb)
        images = []
        for image in rgb:
            # The body of the reference's `_encode_reference_image`, which needs the whole pipeline to call.
            z = ae.encoder(image.permute(2, 0, 1)[None].float() / 127.5 - 1.0)[:, :AE_CHANNELS].float()
            tiles = (1, z.shape[2] // 2, z.shape[3] // 2)
            middle, spread = (t.view(2, 2, AE_CHANNELS).permute(2, 0, 1).repeat(tiles) for t in (shift, scale))
            grid = z.shape[2] // 4
            images.append(((z - middle) / spread).view(1, AE_CHANNELS, grid, 4, grid, 4).permute(0, 2, 4, 3, 5, 1).reshape(1, grid * grid, -1))
        for case, expected in (("edit", images[0]), ("two", torch.cat(images, dim=1))):
            print(f"{case}: reference tokens against the reference's autoencoder {relative(inputs.get_tensor(case + '.references'), expected):.2e}", flush=True)
        tokenizer = Qwen2Tokenizer.from_pretrained(args.tokenizer)
        with safe_open(args.text, "pt") as file:
            for case, prompt in PROMPTS.items():
                turn = "<|im_start|>assistant\n" if case == "t2i" else ""
                tokens = tokenizer(f"<|im_start|>user\n{prompt}<|im_end|>\n{turn}")["input_ids"]
                assert tokens == inputs.get_tensor(case + ".tokens").tolist(), f"{case}: other prompt tokens"
                expected, ours = text_features(file, tokens), inputs.get_tensor(case + ".features")
                assert ours.shape == expected.shape, (ours.shape, expected.shape)
                layers = [relative(ours[..., i :: len(TAPS)], expected[..., i :: len(TAPS)]) for i in range(len(TAPS))]
                print(f"{case}: {len(tokens)} tokens, text features {relative(ours, expected):.2e}; by layer " +
                      ", ".join(f"{t}: {v:.1e}" for t, v in zip(TAPS, layers)) +
                      f"; without the first token {relative(ours[:, 1:], expected[:, 1:]):.2e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("weights", "forward", "encoders", "sample"))
    for name in ("int8", "bf16", "source", "dir", "vae", "rgb", "text", "tokenizer", "case"):
        parser.add_argument("--" + name)
    parser.add_argument("--device", default="cpu", help="where the transformer runs, one block at a time")
    args = parser.parse_args()
    {"weights": weights, "forward": forward, "encoders": encoders, "sample": sample}[args.mode](args)


if __name__ == "__main__":
    main()
