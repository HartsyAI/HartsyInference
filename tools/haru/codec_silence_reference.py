"""Upstream Haru codec (PyTorch, float32, CPU) on speech followed by digital silence: what the user-stream encoder gives for exact zeros.

    python codec_silence_reference.py <haru package dir> <model.safetensors with codec.* keys> <speech.wav> <seconds of zeros> <out dir> [noise dBFS instead of zeros]

Encodes the clip and then the zeros frame by frame with the streaming encoder (as a live session does), prints the RMS of each latent
mean, and writes the clip and the per-frame means so the engine's streaming encoder can be compared with them on the same input.
"""
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

package, weights, wav_path, zeros_seconds, out = sys.argv[1:6]
noise_dbfs = float(sys.argv[6]) if len(sys.argv) > 6 else None  # quiet noise in place of exact zeros
# Import the codec modules without running the package's __init__ (it pulls in the language model and its transformers classes).
import types  # noqa: E402
for name, sub in (('haru', ''), ('haru.models', 'models')):
    stub = types.ModuleType(name)
    stub.__path__ = [str(Path(package) / 'haru' / sub)]
    sys.modules[name] = stub
from haru.config import CodecConfig  # noqa: E402
from haru.models.vibevoice_codec import CodecStream, VibeVoiceCodec  # noqa: E402

torch.set_num_threads(4)
cfg = CodecConfig(latent_dim=64, base_channels=32, ratios=(8, 5, 5, 4, 2, 2),
                  encoder_depths=(3, 3, 3, 3, 3, 3, 8), decoder_depths=(8, 3, 3, 3, 3, 3, 3), norm_eps=1e-5, latent_std=0.5)
codec = VibeVoiceCodec(cfg)
state = {}
with safe_open(weights, framework="pt") as f:
    for key in f.keys():
        if key.startswith("codec."):
            state[key[len("codec."):]] = f.get_tensor(key).float()
codec.load_state_dict(state, strict=True)
codec.eval().requires_grad_(False)

w = wave.open(wav_path)
rate, n = w.getframerate(), w.getnframes()
pcm = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
t_out = np.arange(int(len(pcm) * 24000 / rate)) * rate / 24000
speech = np.interp(t_out, np.arange(len(pcm)), pcm).astype(np.float32)
frame = 3200
speech = speech[: len(speech) // frame * frame]
zeros = np.zeros(int(float(zeros_seconds) * 24000) // frame * frame, np.float32)
if noise_dbfs is not None:
    zeros = (np.random.default_rng(1).standard_normal(len(zeros)) * 10 ** (noise_dbfs / 20)).astype(np.float32)
clip = np.concatenate([speech, zeros])
print("speech frames", len(speech) // frame, "zero frames", len(zeros) // frame)

means = []
with torch.no_grad():
    stream = CodecStream(codec)
    for i in range(len(clip) // frame):
        means.append(stream.encode(torch.from_numpy(clip[i * frame:(i + 1) * frame])[None])[0, 0])
mean = torch.stack(means)  # [T, 64]
rms = mean.pow(2).mean(dim=1).sqrt()
n_speech = len(speech) // frame
print("latent mean RMS per frame, speech part: min %.3f median %.3f max %.3f" % (
    rms[:n_speech].min(), rms[:n_speech].median(), rms[:n_speech].max()))
print("latent mean RMS per frame, zeros part:  min %.3f median %.3f max %.3f" % (
    rms[n_speech:].min(), rms[n_speech:].median(), rms[n_speech:].max()))
print("first 20 zero frames:", [round(float(x), 3) for x in rms[n_speech:n_speech + 20]])
print("last 10 frames:", [round(float(x), 3) for x in rms[-10:]])
print("zero part: frame-to-frame max |diff| of the mean over the last 20 frames: %.6f" % float((mean[-19:] - mean[-20:-1]).abs().max()))

outp = Path(out)
outp.mkdir(parents=True, exist_ok=True)
save_file({"in.clip": torch.from_numpy(clip), "ref.mean": mean.float().contiguous()},
          str(outp / "codec_silence_expected.safetensors"), metadata={"format": "pt"})
