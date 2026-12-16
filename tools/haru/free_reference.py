"""Upstream Haru-4B (PyTorch, CPU) answering one question with its own sampler, the way upstream's demo runs it.

    python free_reference.py <upstream haru/ package dir> <dir with model.safetensors, config.json, tokenizer.json> <user.wav> <voice.wav>
        <card.txt> <out dir> [--seed 1] [--frames 60] [--temperature 0.7]

Nothing is replaced: the torch generator draws the codec noise, the head noise and the text token, as in `haru.run_inference`. The big language-model
matrices stay BF16 in memory and are widened per call (see real_reference.py). Per frame it records the sampled token and its text, the loudness of
the frame's audio, the probabilities of PAD and EOP and of the best text token before sampling, and the input row the model saw (text id, model
latent, user latent), so another implementation can be fed the same rows. Writes frames.json, rows.safetensors and reply.wav into the out dir.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

parser = argparse.ArgumentParser()
parser.add_argument("package")
parser.add_argument("model_dir")
parser.add_argument("user_wav")
parser.add_argument("voice_wav")
parser.add_argument("card_file")
parser.add_argument("out")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--frames", type=int, default=60)
parser.add_argument("--temperature", type=float, default=0.7)
parser.add_argument("--leading-zero-seconds", type=float, default=0.0)
args = parser.parse_args()
sys.path.insert(0, args.package)
model_dir, out = Path(args.model_dir), Path(args.out)
out.mkdir(parents=True, exist_ok=True)

from haru.config import HaruConfig  # noqa: E402
from haru.models.haru import HaruModel  # noqa: E402
import haru.session as session_module  # noqa: E402
from haru.audio import prepare_reference  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _linear(self, x):
    weight = self.weight if self.weight.dtype == torch.float32 else self.weight.float()
    return F.linear(x.float(), weight, self.bias)


def _embedding(self, ids):
    return F.embedding(ids, self.weight).float()


torch.nn.Linear.forward = _linear
torch.nn.Embedding.forward = _embedding
raw_logits: list[torch.Tensor] = []  # the text logits of each frame as the model computes them, before DRY and before PAD/EOP are replaced
stream_logits: list[torch.Tensor] = []  # the F32 PAD/EOP logits of each frame
hiddens: list[torch.Tensor] = []  # the hidden row of each frame: the head's condition


def _model_logits(self, hidden):
    hiddens.append(hidden.detach().float().reshape(-1).clone())
    out = F.linear(hidden.float(), self.lm.embed_tokens.weight.float())
    raw_logits.append(out.detach().reshape(-1).clone())
    return out


def _model_logits_fp32(self, hidden, tokens):
    out = hidden.float() @ self.lm.embed_tokens.weight[tokens].float().T
    stream_logits.append(out.detach().reshape(-1).clone())
    return out


HaruModel.logits = _model_logits
HaruModel.logits_fp32 = _model_logits_fp32

log("building the model (BF16 parameters)")
config = HaruConfig.from_file(model_dir / "config.json")
torch.set_default_dtype(torch.bfloat16)
from transformers.initialization import no_init_weights  # noqa: E402

with no_init_weights():
    model = HaruModel(config)
torch.set_default_dtype(torch.float32)
params = dict(model.named_parameters())
buffers = dict(model.named_buffers())
with safe_open(str(model_dir / "model.safetensors"), framework="pt") as f:
    for name in f.keys():
        tensor = f.get_tensor(name)
        target = params.get(name, buffers.get(name))
        with torch.no_grad():
            target.copy_(tensor)
for name, p in model.named_parameters():
    if not (name.startswith("lm.") and p.dim() >= 2 and "conv1d" not in name):
        p.data = p.data.float()
for name, b in model.named_buffers():
    if b.is_floating_point():
        b.data = b.data.float()
model.eval().requires_grad_(False)
model.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
log("model ready")


def load_wav(path: str) -> np.ndarray:
    w = wave.open(path)
    rate = w.getframerate()
    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    grid = np.arange(int(len(pcm) * 24000 / rate)) * rate / 24000
    return np.interp(grid, np.arange(len(pcm)), pcm).astype(np.float32)


FRAME = config.frame_samples
user = load_wav(args.user_wav)
if args.leading_zero_seconds > 0:
    user = np.concatenate([np.zeros(int(args.leading_zero_seconds * 24000), np.float32), user])
user = user[: args.frames * FRAME]
user = np.pad(user, (0, args.frames * FRAME - len(user)))
voice = prepare_reference(load_wav(args.voice_wav))
card = Path(args.card_file).read_text(encoding="utf-8").strip()

# Record the rows the language model is given and the logits the sampler sees; neither changes a value.
rows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
original_embed = HaruModel.embed


masks: list = []
means: list[torch.Tensor] = []  # the codec means before the noise: the reference clip first, then one per user frame
original_codec_sample = model.codec.sample


def recording_codec_sample(mean, generator=None):
    means.append(mean.detach().float().reshape(-1, mean.shape[-1]).clone())
    return original_codec_sample(mean, generator)


model.codec.sample = recording_codec_sample


def recording_embed(self, tokens, model_latents, user_latents, *rest, **kwargs):
    if not masks:
        masks.append((rest[0].detach().reshape(-1).clone(), rest[1].detach().reshape(-1).clone()) if len(rest) >= 2 else None)
    rows.append((tokens.detach().reshape(-1).clone(), model_latents.detach().reshape(-1, model_latents.shape[-1]).clone(),
                 user_latents.detach().reshape(-1, user_latents.shape[-1]).clone()))
    return original_embed(self, tokens, model_latents, user_latents, *rest, **kwargs)


HaruModel.embed = recording_embed
stats: list[dict] = []
sampler_inputs: list[torch.Tensor] = []
original_sample = session_module.sample_token


def recording_sample(logits, temperature, top_k, top_p, generator):
    sampler_inputs.append(logits[0].detach().float().clone())
    p = torch.softmax(logits[0].float(), dim=-1)
    pad, eop = config.pad_token_id, config.eop_token_id
    text_p = p.clone()
    text_p[[pad, eop]] = 0
    stats.append({"pPad": float(p[pad]), "pEop": float(p[eop]), "pBestText": float(text_p.max()), "bestText": int(text_p.argmax())})
    return original_sample(logits, temperature, top_k, top_p, generator)


session_module.sample_token = recording_sample

cfg = session_module.DuplexConfig(temperature=args.temperature, seed=args.seed)
session = session_module.DuplexSession(model, system_prompt=card, reference=voice, config=cfg)
frames = []
with torch.no_grad():
    started = time.time()
    frames.append(session.start())
    log(f"start: prompt {session.prompt_length} positions, {time.time() - started:.1f} s")
    for i in range(args.frames - 1):
        frames.append(session.step(user[i * FRAME : (i + 1) * FRAME]))
        s = stats[-1]
        log(f"frame {i + 1}/{args.frames - 1}: token {frames[-1].token} {frames[-1].text!r} pPad {s['pPad']:.3f} pEop {s['pEop']:.3f} {frames[-1].seconds:.1f} s")


def dbfs(a: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(a, dtype=np.float64)))) if len(a) else 0.0
    return -200.0 if rms <= 0 else 20 * float(np.log10(rms))


records = [{"frame": f.index, "token": f.token, "text": f.text, "audioDbfs": round(dbfs(f.audio), 1), **stats[i]} for i, f in enumerate(frames)]
(out / "frames.json").write_text(json.dumps({"seed": args.seed, "temperature": args.temperature, "promptLength": session.prompt_length,
                                             "frames": records}, ensure_ascii=False, indent=1), encoding="utf-8")
tensors = {"prompt.tokens": rows[0][0].to(torch.int32), "prompt.model_latents": rows[0][1], "prompt.user_latents": rows[0][2]}
steps = rows[1:]
if steps:
    tensors["steps.tokens"] = torch.cat([r[0] for r in steps]).to(torch.int32)
    tensors["steps.model_latents"] = torch.cat([r[1] for r in steps])
    tensors["steps.user_latents"] = torch.cat([r[2] for r in steps])
tensors["frames.hidden"] = torch.stack(hiddens)
tensors["frames.text_logits"] = torch.stack(raw_logits)
tensors["frames.stream_logits"] = torch.stack(stream_logits)
tensors["frames.tokens"] = torch.tensor([f.token for f in frames], dtype=torch.int32)
try:
    # Upstream's sampler input: what sample_token received (after DRY, the EOP bias and the ban), for the rest of the chain.
    tensors["frames.sampler_logits"] = torch.stack(sampler_inputs)
    if masks[0] is not None:
        tensors["prompt.model_mask"] = masks[0][0].to(torch.int32)
        tensors["prompt.user_mask"] = masks[0][1].to(torch.int32)
    tensors["prompt.reference_means"] = means[0]
    tensors["steps.user_means"] = torch.cat(means[1:])
    # The opening turn (speak_first) built from the same card and voice: ids and masks, and the encoded-silence latent.
    from haru.prompt import build_prompt, silence_latent  # noqa: E402

    opening = build_prompt(config, model.codec, model.tokenizer, card, torch.as_tensor(voice), True, torch.Generator().manual_seed(1))
    tensors["speakfirst.tokens"] = opening.tokens.to(torch.int32)
    tensors["speakfirst.model_mask"] = opening.model_mask.to(torch.int32)
    tensors["speakfirst.user_mask"] = opening.user_mask.to(torch.int32)
    tensors["speakfirst.model_latents"] = opening.model_latents.float()
    tensors["speakfirst.user_latents"] = opening.user_latents.float()
    tensors["silence_latent"] = silence_latent(model.codec).float().reshape(-1)
except Exception as error:  # the extras must not lose the run
    log(f"extra dumps failed: {error!r}")
tensors["in.user"] = torch.from_numpy(user)
tensors["in.voice"] = torch.from_numpy(voice)
save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / "rows.safetensors"), metadata={"format": "pt"})
reply = np.concatenate([f.audio for f in frames])
with wave.open(str(out / "reply.wav"), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(24000)
    w.writeframes((np.clip(reply, -1, 1) * 32767).astype("<i2").tobytes())
log(f"written: text {''.join(f.text for f in frames)!r}")
