"""Reference ("oracle") dump for Stable Audio Open 1.0, fp32, from the official code.

Runs stable-audio-tools' own DiffusionTransformer, NumberConditioner, T5Conditioner maths, Oobleck autoencoder and `sample_k`
over its vendored k-diffusion `sample_dpmpp_3m_sde`, and writes every stage to one safetensors file:

  ids, t5                     padded prompt ids and the masked, zero-padded T5-base states [1, 128, 768]
  start, total                the two timing embeddings
  full.x / .t / .cond / .uncond   one forward per CFG branch over the full trained window (1024 latent frames)
  noise, sigmas, draw.<i>     the trajectory's unit noise, schedule and SDE draws (independent unit normals)
  denoised.<i>, x.<i>         the guided denoised estimate at step i and the latent entering step i
  latent, pcm                 the final latent and its decoded audio

Differences from a stock run, all deliberate: T5 runs in fp32 (upstream casts it to fp16), CFG is the plain formula the model
was released with (`apg_scale=0`; later stable-audio-tools versions default to APG), and the Brownian tree is replaced by saved
independent normals, which is what its increments over disjoint intervals are.

Source, cloned into an empty directory that is never the working directory:
  https://github.com/Stability-AI/stable-audio-tools @ 3241adba4fc2a85cf5b29d9eb68d42f40a28e820
It imports packages this run does not use (torchaudio, torchsde, ...); those that are not installed are replaced by stubs.

    python -I tests/python-reference/dump_stable_audio_open1.py --tools <clone> \
        --ckpt <models>/Audio/music/Comfy-Org--stable-audio-open-1.0/stable-audio-open-1.0.safetensors \
        --t5 <models>/Audio/music/google-t5--t5-base/model.safetensors --t5-meta <dir with config.json, tokenizer.json> \
        --out <file.safetensors>

`--tiny` instead writes the committed unit fixture (tests/HartsyInference.Diffusion.Tests/Fixtures/stable_audio_open1_tiny):
a small random DiT and conditioners with the released structure, run through the same trajectory. It needs only --tools and --out.

`--small <dir>` instead dumps Stable Audio Open Small from the files the engine loads (FastVideo/stable-audio-open-small-Diffusers
under <dir>; the decoder is read from --ckpt, whose tensors are the same): ids, t5 and total, one forward over the 256-frame window,
and the 8-step ping-pong trajectory with its noise recorded, on the logSNR schedule the model was released with (-6 to 2; the pinned
commit has since moved its start to -6.2).

`--bench` instead times a full generation (1024 frames, 100 steps) on --device and writes the audio next to --out as a WAV.
"""

from __future__ import annotations

import argparse
import importlib.abc
import importlib.machinery
import importlib.util
import math
import re
import sys
import time
from unittest.mock import MagicMock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DIT = dict(io_channels=64, embed_dim=1536, depth=24, num_heads=24, cond_token_dim=768, global_cond_dim=1536,
           project_cond_tokens=False, transformer_type="continuous_transformer", diffusion_objective="v")
VAE = dict(channels=128, c_mults=[1, 2, 4, 8, 16], strides=[2, 4, 4, 8, 8], use_snake=True)


class _StubLoader(importlib.abc.Loader):
    def create_module(self, spec):
        module = MagicMock(name=spec.name)
        module.__path__, module.__spec__, module.__name__ = [], spec, spec.name
        return module

    def exec_module(self, module):
        pass


class _StubMissing(importlib.abc.MetaPathFinder):
    """Last on sys.meta_path: serves a stub for the packages named here when they are not installed."""

    names = ("torchaudio", "alias_free_torch", "torchsde", "torchdiffeq", "einops_exts", "local_attention", "clip", "dctorch",
             "vector_quantize_pytorch", "x_transformers", "k_diffusion", "pytorch_lightning", "pywt")
    stubbed: list[str] = []

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] not in self.names:
            return None
        self.stubbed.append(name)
        return importlib.machinery.ModuleSpec(name, _StubLoader(), is_package=True)


def weights(path: str, prefix: str, device: str, dtype=torch.float32) -> dict[str, torch.Tensor]:
    with safe_open(path, "pt", device="cpu") as f:
        return {k[len(prefix):]: f.get_tensor(k).to(device, dtype) for k in f.keys() if k.startswith(prefix)}


TINY = DIT | dict(io_channels=4, embed_dim=64, depth=2, num_heads=2, cond_token_dim=32, global_cond_dim=64)


def build(args):
    from transformers import AutoTokenizer, T5Config, T5EncoderModel
    sys.meta_path.append(_StubMissing())
    from stable_audio_tools.models.autoencoders import OobleckDecoder
    from stable_audio_tools.models.conditioners import NumberConditioner
    from stable_audio_tools.models.dit import DiffusionTransformer

    dev = args.device
    tokenizer = AutoTokenizer.from_pretrained(args.t5_meta)
    t5 = T5EncoderModel(T5Config.from_pretrained(args.t5_meta)).eval()
    missing, _ = t5.load_state_dict(weights(args.t5, "", "cpu"), strict=False)
    assert set(missing) <= {"encoder.embed_tokens.weight"}, missing
    numbers = {}
    for name in ("seconds_start", "seconds_total"):
        numbers[name] = NumberConditioner(768, min_val=0, max_val=512)
        numbers[name].load_state_dict(weights(args.ckpt, f"conditioner.conditioners.{name}.", "cpu"))
    dit = DiffusionTransformer(**DIT).eval()
    dit.load_state_dict(weights(args.ckpt, "model.model.", "cpu"))
    vae = OobleckDecoder(out_channels=2, latent_dim=64, final_tanh=False, **VAE).eval()
    vae.load_state_dict(weights(args.ckpt, "pretransform.model.decoder.", "cpu"))
    print("stubbed modules:", sorted({n.split(".")[0] for n in _StubMissing.stubbed}))
    return tokenizer, t5.to(dev), {k: v.to(dev) for k, v in numbers.items()}, dit.to(dev), vae.to(dev)


def encode(args, tokenizer, t5, numbers):
    # T5Conditioner.forward: pad to max_length, mask the encoder, zero the padded rows.
    enc = tokenizer([args.prompt], truncation=True, max_length=128, padding="max_length", return_tensors="pt").to(args.device)
    states = t5(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"].bool())["last_hidden_state"]
    states = states * enc["attention_mask"].unsqueeze(-1).float()
    start = numbers["seconds_start"]([0.0], args.device)[0]
    total = numbers["seconds_total"]([args.seconds], args.device)[0]
    # The mask is passed because upstream passes it; the DiT discards it (dit.py sets cross_attn_cond_mask = None), so the engine
    # has none. The same holds for Open Small below.
    # ConditionedDiffusionModel.get_conditioning_inputs: cross-attention concatenates on the sequence, global on channels.
    cross = torch.cat([states, start, total], dim=1)
    mask = torch.cat([enc["attention_mask"].bool(), torch.ones(1, 2, dtype=torch.bool, device=args.device)], dim=1)
    glob = torch.cat([start, total], dim=-1).squeeze(1)
    return enc["input_ids"], states, start, total, dict(cross_attn_cond=cross, cross_attn_cond_mask=mask, global_embed=glob)


def normal(seed, *shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def trajectory(args, dit, cond, noise, out):
    """`sample_k` at the model card's settings, with every draw, state and denoised estimate recorded into `out`."""
    from stable_audio_tools.inference import k_diffusion as K
    from stable_audio_tools.inference.sampling import sample_k
    draws = iter(range(args.steps))

    class Replay:
        def __init__(self, x, *_, **__):
            self.shape = x.shape

        def __call__(self, sigma, sigma_next):
            i = next(draws)
            out[f"draw.{i}"] = normal(100 + i, *self.shape).to(args.device)
            return out[f"draw.{i}"]

    def record(info):
        i = info["i"]
        out[f"x.{i}"], out[f"denoised.{i}"] = info["x"].clone(), info["denoised"].clone()

    K.sampling.BrownianTreeNoiseSampler = Replay
    out["noise"] = noise
    out["sigmas"] = K.sampling.get_sigmas_polyexponential(args.steps, 0.3, 500, 1.0, device=args.device)
    out["latent"] = sample_k(dit, noise, steps=args.steps, sampler_type="dpmpp-3m-sde", sigma_min=0.3, sigma_max=500,
                             device=args.device, callback=record, **cond, cfg_scale=args.cfg, apg_scale=0.0)


def save(args, out, **meta):
    meta |= dict(seconds=str(args.seconds), cfg=str(args.cfg), torch=torch.__version__, device=args.device)
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in out.items()}, args.out, metadata=meta)
    print(f"wrote {len(out)} tensors to {args.out}")


@torch.no_grad()
def tiny(args):
    sys.meta_path.append(_StubMissing())
    from stable_audio_tools.models.conditioners import NumberConditioner
    from stable_audio_tools.models.dit import DiffusionTransformer
    torch.manual_seed(3)
    dit = DiffusionTransformer(**TINY).eval()
    numbers = [NumberConditioner(32, min_val=0, max_val=512) for _ in range(2)]
    for i, (name, w) in enumerate(dit.named_parameters()):
        if w.abs().sum() == 0:  # upstream zero-initialises the residual outputs; give them something to compute
            w.copy_(0.05 * normal(1000 + i, *w.shape))
    text = torch.cat([normal(5, 1, 5, 32), torch.zeros(1, 7, 32)], dim=1)
    start, total = numbers[0]([1.5], "cpu")[0], numbers[1]([args.seconds], "cpu")[0]
    cond = dict(cross_attn_cond=torch.cat([text, start, total], dim=1), global_embed=torch.cat([start, total], dim=-1).squeeze(1),
                cross_attn_cond_mask=torch.tensor([[True] * 5 + [False] * 7 + [True] * 2]))
    out = {f"model.model.{k}": v for k, v in dit.state_dict().items()}
    for name, module in zip(("seconds_start", "seconds_total"), numbers):
        out |= {f"conditioner.conditioners.{name}.{k}": v for k, v in module.state_dict().items()}
    out |= {"text": text[:, :5], "cross": cond["cross_attn_cond"], "global": cond["global_embed"]}
    trajectory(args, dit, cond, normal(11, 1, 4, 24), out)

    # Open Small's structure in the same DiT class: QK-LayerNorm, projected condition tokens, one KV head per query head.
    small = DiffusionTransformer(**TINY | dict(depth=1, global_cond_dim=32, project_cond_tokens=True, attn_kwargs=dict(qk_norm="ln"))).eval()
    for i, (name, w) in enumerate(small.named_parameters()):
        if w.abs().sum() == 0 or "_norm." in name:
            w.add_(0.05 * normal(2000 + i, *w.shape))
    out |= {f"small.model.{k}": v for k, v in small.state_dict().items()}
    x, tokens, glob = normal(21, 1, 4, 24), normal(22, 1, 9, 32), normal(23, 1, 32)
    out |= {"small.x": x, "small.cross": tokens, "small.global": glob,
            "small.out": small(x, torch.tensor([0.4]), cross_attn_cond=tokens, global_embed=glob)}
    save(args, out)


@torch.no_grad()
def small(args):
    from transformers import AutoTokenizer, T5Config, T5EncoderModel
    sys.meta_path.append(_StubMissing())
    from stable_audio_tools.inference import sampling
    from stable_audio_tools.models.autoencoders import OobleckDecoder
    from stable_audio_tools.models.conditioners import NumberConditioner
    from stable_audio_tools.models.dit import DiffusionTransformer
    part = lambda name: f"{args.small}/{name}/diffusion_pytorch_model.safetensors"
    dit = DiffusionTransformer(io_channels=64, embed_dim=1024, depth=16, num_heads=8, cond_token_dim=768, global_cond_dim=768,
                               transformer_type="continuous_transformer", attn_kwargs=dict(qk_norm="ln"),
                               diffusion_objective="rf_denoiser").eval()
    # The repack renames the block norms' gamma and beta; everything else keeps the official names.
    norm = re.compile(r"(pre_norm|cross_attend_norm|ff_norm)\.(weight|bias)$")
    dit.load_state_dict({norm.sub(lambda m: f"{m[1]}.{'gamma' if m[2] == 'weight' else 'beta'}", k): v
                         for k, v in weights(part("transformer"), "", "cpu").items()})
    number = NumberConditioner(768, min_val=0, max_val=256)
    number.load_state_dict(weights(part("conditioner"), "conditioners.seconds_total.", "cpu"))
    vae = OobleckDecoder(out_channels=2, latent_dim=64, final_tanh=False, **VAE).eval()
    vae.load_state_dict(weights(args.ckpt, "pretransform.model.decoder.", "cpu"))
    t5 = T5EncoderModel(T5Config.from_pretrained(args.t5_meta)).eval()
    t5.load_state_dict(weights(args.t5, "", "cpu"), strict=False)

    enc = AutoTokenizer.from_pretrained(args.t5_meta)([args.prompt], truncation=True, max_length=64, padding="max_length", return_tensors="pt")
    mask = enc["attention_mask"]
    states = t5(input_ids=enc["input_ids"], attention_mask=mask.bool())["last_hidden_state"] * mask.unsqueeze(-1).float()
    total = number([args.seconds], "cpu")[0]
    cond = dict(cross_attn_cond=torch.cat([states, total], dim=1), global_embed=total.squeeze(1),
                cross_attn_cond_mask=torch.cat([mask.bool(), torch.ones(1, 1, dtype=torch.bool)], dim=1))
    out = {"ids": enc["input_ids"].int(), "t5": states, "total": total, "full.x": normal(7, 1, 64, 256)}
    out["full.out"] = dit(out["full.x"], torch.tensor([0.75]), **cond)

    out["noise"] = normal(11, 1, 64, 256)
    sigmas = torch.sigmoid(-torch.linspace(-6, 2, 9))
    sigmas[0], sigmas[-1] = 1, 0
    out["sigmas"] = sigmas

    def replay(x):
        i = sum(k.startswith("draw.") for k in out)
        out[f"draw.{i}"] = normal(100 + i, *x.shape)
        return out[f"draw.{i}"]

    original, torch.randn_like = torch.randn_like, replay
    try:
        out["latent"] = sampling.sample_flow_pingpong(dit, out["noise"], sigmas, **cond)
    finally:
        torch.randn_like = original
    out["pcm"] = vae(out["latent"])
    save(args, out, prompt=args.prompt)


@torch.no_grad()
def dump(args):
    tokenizer, t5, numbers, dit, vae = args.models
    if args.half:  # how far the official fp16 run sits from fp32: the yardstick for the engine's F16 block loop
        dit.half()
    ids, states, start, total, cond = encode(args, tokenizer, t5, numbers)
    out = dict(ids=ids.int(), t5=states, start=start, total=total)

    full = normal(7, 1, 64, 1024).to(args.device)
    t = torch.tensor([0.75], device=args.device)
    out |= {"full.x": full, "full.t": t, "full.cond": dit(full, t, **cond),
            "full.uncond": dit(full, t, **{**cond, "cross_attn_cond": torch.zeros_like(cond["cross_attn_cond"])})}
    # How far dropping the zero rows moves the output: the official DiT discards the cross-attention mask it is given.
    real = int(cond["cross_attn_cond_mask"].sum())
    short = torch.cat([cond["cross_attn_cond"][:, : real - 2], cond["cross_attn_cond"][:, -2:]], dim=1)
    bare = dit(full, t, cross_attn_cond=short, global_embed=cond["global_embed"])
    ref = out["full.cond"]
    print(f"without the {128 - (real - 2)} zero rows: relative L2 difference {float((bare - ref).norm() / ref.norm()):.4f}")

    trajectory(args, dit, cond, normal(11, 1, 64, args.frames).to(args.device), out)
    out["pcm"] = vae(out["latent"])
    save(args, out, prompt=args.prompt, dit=str(next(dit.parameters()).dtype))


@torch.no_grad()
def bench(args):
    import numpy as np
    import scipy.io.wavfile
    from stable_audio_tools.inference import k_diffusion as K
    from stable_audio_tools.inference.sampling import sample_k
    tokenizer, t5, numbers, dit, vae = args.models
    dtype = torch.float16 if args.half else torch.float32
    dit.to(dtype)
    cuda = args.device.startswith("cuda")

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    K.sampling.BrownianTreeNoiseSampler = lambda x, *_, **__: lambda a, b: torch.randn_like(x)
    torch.manual_seed(args.seed)
    for lap in range(args.laps):
        t0 = clock()
        *_, cond = encode(args, tokenizer, t5, numbers)
        cond = {k: v.to(dtype) if v.is_floating_point() else v for k, v in cond.items()}
        t1 = clock()
        noise = torch.randn(1, 64, 1024, device=args.device)

        def model(x, t, **kw):
            return dit(x.to(dtype), t, **kw).float()

        latent = sample_k(model, noise, steps=args.bench_steps, sampler_type="dpmpp-3m-sde", sigma_min=0.3, sigma_max=500,
                          device=args.device, **cond, cfg_scale=args.cfg, apg_scale=0.0)
        t2 = clock()
        pcm = vae(latent.float())
        t3 = clock()
        peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else math.nan
        print(f"lap {lap}: encode {t1 - t0:.2f}s, {args.bench_steps} steps {t2 - t1:.2f}s ({(t2 - t1) / args.bench_steps * 1000:.0f} ms each), "
              f"decode {t3 - t2:.2f}s, total {t3 - t0:.2f}s, peak allocated {peak:.0f} MiB, dit {dtype}", flush=True)
    samples = pcm[0, :, : int(args.seconds * 44100)].clamp(-1, 1).T.cpu().numpy()
    scipy.io.wavfile.write(args.out + ".wav", 44100, (samples * 32767).astype(np.int16))


def main():
    p = argparse.ArgumentParser()
    for name in ("--tools", "--out"):
        p.add_argument(name, required=True)
    for name in ("--ckpt", "--t5", "--t5-meta"):
        p.add_argument(name)
    p.add_argument("--prompt", default="128 BPM tech house drum loop")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--cfg", type=float, default=7)
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--small", metavar="DIR")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--bench-steps", type=int, default=100)
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--half", action="store_true", help="run the DiT in fp16, as the official tool's --model-half does")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    sys.path.insert(0, args.tools)
    if args.tiny:
        tiny(args)
        return
    if args.small:
        small(args)
        return
    args.models = build(args)
    (bench if args.bench else dump)(args)


if __name__ == "__main__":
    main()
