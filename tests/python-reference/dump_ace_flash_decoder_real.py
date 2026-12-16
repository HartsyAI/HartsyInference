"""Upstream's ACE Music V1 Flash audio decoder on the released weights, for the latents dump_ace_flash_flow_real.py wrote. For AceFlashDecoderRealTests; the output is not committed.

The reference runs in F32 on the CPU: on CUDA the inverse Fourier transform leaves noise between 23.5 and 24 kHz, 4e-3 of the signal, that neither the CPU nor this engine has. With a
CUDA card it also prints the time, the memory and the distance of F32, TF32 (PyTorch's default) and upstream's default F16 there.

Usage: python -I dump_ace_flash_decoder_real.py <ACE-Music-V1-Flash checkout> <folder holding loguru.py, or -> <release>/decoder <folder with flow_reference.safetensors, also the output>
Reference: github.com/ACE-Music/ACE-Music-V1-Flash @ 009c3c6b22ec88ce1309a5f461a0ed292bb120a1, weights ACE-Music/ACE-Music-V1-Flash @ 24af681c6be59f85cca8213a898de2e0b854ea04.
"""
import os
import sys
import time
from pathlib import Path

os.environ["ACEMUSIC_COMPILE"] = "0"
sys.path.insert(0, sys.argv[1])
if sys.argv[2] != "-":
    sys.path.insert(0, sys.argv[2])
import torch
from safetensors.torch import load_file, save_file

from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

folder = Path(sys.argv[4])
latents = load_file(str(folder / "flow_reference.safetensors"))["latents"]
os.environ["ACEMUSIC_DECODER_HALF"] = "0"
pcm = AceMusicFlashAudioDecoder(Path(sys.argv[3]), "cpu").decode(latents).contiguous().clone()
print("peak", float(pcm.abs().max()))
save_file({"pcm": pcm}, str(folder / "decoder_reference.safetensors"))
for name, half, tf32 in (("F32", "0", False), ("TF32", "0", True), ("F16", "1", True)) if torch.cuda.is_available() else ():
    torch.backends.cudnn.allow_tf32 = tf32
    os.environ["ACEMUSIC_DECODER_HALF"] = half
    decoder = AceMusicFlashAudioDecoder(Path(sys.argv[3]), "cuda")
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        started = time.perf_counter()
        got = decoder.decode(latents).cpu()
        seconds = time.perf_counter() - started
    print(name, "on CUDA", round(seconds, 2), "s, peak", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB allocated, against the CPU", float((got - pcm).norm() / pcm.norm()))
    del decoder
    torch.cuda.empty_cache()
