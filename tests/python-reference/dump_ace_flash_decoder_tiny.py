"""A tiny random ACE Music V1 Flash audio decoder, what upstream decodes with it (23 frames, and the first 1 and 12 of them alone), and
upstream's listening gain and soft clip on a made-up signal, for AceFlashDecoderTests.

Usage: python -I dump_ace_flash_decoder_tiny.py <ACE-Music-V1-Flash checkout> <folder holding loguru.py, or -> <output dir>
Reference: github.com/ACE-Music/ACE-Music-V1-Flash @ 009c3c6b22ec88ce1309a5f461a0ed292bb120a1
(audio_decoder.py, audio_decoder_model.py, audio_output.py).
CPU, F32. The output goes to tests/HartsyInference.Audio.Tests/Fixtures/AceFlash (committed; random weights only). Samples are kept one in seven.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["ACEMUSIC_COMPILE"] = "0"
sys.path.insert(0, sys.argv[1])
if sys.argv[2] != "-":
    sys.path.insert(0, sys.argv[2])
import numpy as np
import torch
from safetensors.torch import save_file

from acemusic import audio_output
from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
from acemusic.backend.pytorch.audio_decoder_model import SnakeBeta1d, SnakeBeta2d, SpecDecoder

WIDTH, CHUNK, OVERLAP, FRAMES = 3, 12, 4, 23
generator = torch.Generator().manual_seed(9)
model = SpecDecoder(C0=WIDTH)
weights = {}
for name, module in model.named_modules():
    if isinstance(module, (SnakeBeta1d, SnakeBeta2d)):
        weights[name + ".alpha"] = 0.5 + 2 * torch.rand(module.alpha.shape, generator=generator)
        weights[name + ".inverse_beta"] = 0.5 + torch.rand(module.alpha.shape, generator=generator)
    elif isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
        shape = module.weight.shape
        inner = shape[0 if isinstance(module, torch.nn.ConvTranspose2d) else 1]
        value = torch.randn(shape, generator=generator) * (1.0 / (inner * shape[2:].numel())) ** 0.5
        if isinstance(module, torch.nn.ConvTranspose2d):
            value = value.permute(1, 2, 3, 0)
        elif value.ndim == 4:
            value = value.permute(0, 2, 3, 1)
        if value.ndim == 3 or value.shape[1:3] == (1, 1):
            value = value.reshape(shape[0], shape[1])
        weights[name + ".weight"] = value
        weights[name + ".bias"] = 0.1 * torch.randn(module.bias.shape, generator=generator)
out = Path(sys.argv[3])
weights = {k: v.contiguous().clone() for k, v in weights.items()}
save_file(weights, str(out / "ace_flash_decoder_tiny.safetensors"))
latents = torch.randn(FRAMES, 128, generator=generator)
with tempfile.TemporaryDirectory() as folder:
    save_file(weights, str(Path(folder) / "weights.safetensors"))
    (Path(folder) / "config.json").write_text(json.dumps(dict(width=WIDTH, chunk_frames=CHUNK, chunk_overlap=OVERLAP)))
    decoder = AceMusicFlashAudioDecoder(Path(folder), "cpu")
    pcm, one, chunk = (decoder.decode(latents[:n])[::7].contiguous().clone() for n in (FRAMES, 1, CHUNK))
t = np.arange(48000 * 5 + 777, dtype=np.float64)
envelope = 0.2 + 0.8 * np.abs(np.sin(t / 30000))
left = envelope * (0.6 * np.sin(t * 0.031) + 0.5 * np.sin(t * 1.9))
right = envelope * (0.4 * np.sin(t * 0.007) + 0.7 * np.sin(t * 0.43))
signal = np.stack((left, right), axis=1).astype(np.float32)
gain = audio_output.track_gain(signal)


def master(level):
    starts = range(0, len(signal), audio_output.BLOCK)
    parts = [audio_output.processed_range(signal, s, min(s + audio_output.BLOCK, len(signal)), level) for s in starts]
    return torch.from_numpy(np.concatenate(parts)[::70].astype(np.float32).copy())


expected = {"latents": latents, "pcm": pcm, "pcm_1": one, "pcm_12": chunk, "gain": torch.tensor([gain], dtype=torch.float64)}
expected |= {"mastered": master(gain), "clipped": master(3 * gain)}
save_file(expected, str(out / "ace_flash_decoder_tiny_expected.safetensors"))
print(pcm.shape, float(pcm.std()), "gain", gain)
