"""Upstream's ACE Music V1 Flash audio decoder on the released weights, for the latents dump_ace_flash_flow_real.py wrote, in F32, TF32 and upstream's default F16. For
AceFlashDecoderRealTests; the output is not committed.

Usage: python -I dump_ace_flash_decoder_real.py <ACE-Music-V1-Flash checkout> <folder holding loguru.py, or -> <release>/decoder <folder with flow_reference.safetensors, also the output>
Reference: github.com/ACE-Music/ACE-Music-V1-Flash @ 009c3c6b22ec88ce1309a5f461a0ed292bb120a1, weights ACE-Music/ACE-Music-V1-Flash @ 24af681c6be59f85cca8213a898de2e0b854ea04.
Needs a CUDA card.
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
out = {}
# PyTorch's convolutions run TF32 unless told otherwise.
for name, half, tf32 in (("pcm", "0", False), ("pcm_tf32", "0", True), ("pcm_f16", "1", True)):
    torch.backends.cudnn.allow_tf32 = tf32
    os.environ["ACEMUSIC_DECODER_HALF"] = half
    decoder = AceMusicFlashAudioDecoder(Path(sys.argv[3]), "cuda")
    torch.cuda.reset_peak_memory_stats()
    for run in ("first", "second"):
        started = time.perf_counter()
        out[name] = decoder.decode(latents).cpu()
        print(name, run, "run", round(time.perf_counter() - started, 2), "s, peak", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB allocated")
    del decoder
    torch.cuda.empty_cache()
for name in ("pcm_tf32", "pcm_f16"):
    print(name, "against plain F32, relRMS", float((out[name] - out["pcm"]).norm() / out["pcm"].norm()))
print("peak", float(out["pcm"].abs().max()))
save_file({k: v.contiguous().clone() for k, v in out.items()}, str(folder / "decoder_reference.safetensors"))
