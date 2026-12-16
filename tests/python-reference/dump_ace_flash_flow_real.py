"""Upstream's ACE Music V1 Flash flow stage on the released weights, for the song dump_ace_flash_lm_real.py wrote: the two text encodings, one model call in BF16 and in F32, the
solved latents, a longer song in windows, and what it took. For AceFlashFlowRealTests; the output is not committed.

Usage: python -I dump_ace_flash_flow_real.py <ACE-Music-V1-Flash checkout> <folder holding loguru.py, or -> <release>/dit <folder with song.json, also the output>
Reference: github.com/ACE-Music/ACE-Music-V1-Flash @ 009c3c6b22ec88ce1309a5f461a0ed292bb120a1, weights ACE-Music/ACE-Music-V1-Flash @ 24af681c6be59f85cca8213a898de2e0b854ea04.
Needs a CUDA card with about 8 GB free. The text encoders run in BF16, not in upstream's optional 4 bits.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["ACEMUSIC_ENCODER_BITS"] = "0"
sys.path.insert(0, sys.argv[1])
if sys.argv[2] != "-":
    sys.path.insert(0, sys.argv[2])
import torch
from safetensors.torch import save_file

from acemusic.backend.pytorch import dit
from acemusic.backend.pytorch.dit_noise import seeded_noise
from acemusic.lm.conditions import Condition, format_condition
from acemusic.lm.contract import parse_cot_metadata

folder = Path(sys.argv[4])
song = json.loads((folder / "song.json").read_text(encoding="utf-8"))
meta = parse_cot_metadata(song["plan"])
request = dict(caption=meta.get("caption") or song["caption"], lyrics=song["lyrics"], duration_seconds=song["duration"], bpm=meta.get("bpm"),
               timesignature=meta.get("timesignature"), keyscale=meta.get("keyscale"), vocal_language=meta.get("language"))
runtime = dit.AceMusicFlashDiT(Path(sys.argv[3]), "cuda")
torch.cuda.reset_peak_memory_stats()
frames = len(song["codes"])
SEED = 11
out = {"noise": seeded_noise(frames, SEED)}
latents, info = runtime.generate(song["codes"], request, torch.zeros(0, 128), seed=SEED, full_context=True)
print({k: v for k, v in info.items() if k != "condition"}, "peak", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB allocated")
torch.cuda.synchronize()
started = time.perf_counter()
runtime.generate(song["codes"], request, torch.zeros(0, 128), seed=SEED, full_context=True)
print("second run", round(time.perf_counter() - started, 2), "s")
(prompt, lyric), _ = runtime._conditions(request)
out.update(latents=latents, prompt=prompt.float(), lyric=lyric.float())
# The tokens again and again to 1,481 frames: three windows of 768 that share 256, 16 of them rendered again. The last has 457 frames.
long, windows = (song["codes"] * 8)[:1481], torch.zeros(0, 128, device="cuda")
assert len(long) == 1481
while len(windows) < len(long):
    start = max(0, len(windows) - 256)
    part, _ = runtime.generate(long[start:start + dit.WINDOW_FRAMES], request, windows[start:], seed=SEED, redo=min(16, len(windows) - start))
    windows = torch.cat((windows[:start], part))
out.update(latents_windows=windows, codes_windows=torch.tensor(long, dtype=torch.int32))
texts = format_condition(Condition(**request))
ids = [runtime.tokenizer(t, add_special_tokens=False, truncation=True, max_length=n).input_ids for t, n in zip(texts, (512, 2048))]
(folder / "condition.json").write_text(json.dumps(dict(prompt=texts[0], lyric=texts[1], prompt_ids=ids[0], lyric_ids=ids[1])), encoding="utf-8")
padded = frames + frames % 2
source = runtime.silence.repeat(1, 1)[:padded]
value = torch.cat((out["noise"].cuda(), source[frames:]))
codes = torch.tensor(song["codes"] + song["codes"][-1:] * (padded - frames), device="cuda")
mask = (torch.arange(padded, device="cuda") < frames).long()
call = lambda model: model(value, source, mask, codes, torch.tensor([1.0], device="cuda"), prompt.to(model.proj_in.weight.dtype), lyric.to(model.proj_in.weight.dtype))[:frames].float()
with torch.inference_mode():
    narrow = call(runtime.model)
    for embedding, tower in runtime.encoders.values():
        tower.to("cpu")
    wide = call(runtime.model.float())
out.update(velocity=wide, velocity_bf16=narrow)
print("one call, BF16 against F32, relRMS", float((narrow - wide).norm() / wide.norm()))
save_file({k: v.detach().cpu().contiguous().clone() for k, v in out.items()}, str(folder / "flow_reference.safetensors"))
