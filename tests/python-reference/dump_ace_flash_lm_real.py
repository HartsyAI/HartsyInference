"""Upstream's ACE Music V1 Flash language model on the released weights: one short song as it samples it (BF16), then the logits of the same tokens in F32 and in BF16, its
tokenizer's ids for a few texts, and what it took. For AceFlashLanguageModelRealTests; the output is not committed.

Usage: python -I dump_ace_flash_lm_real.py <ACE-Music-V1-Flash checkout> <folder holding loguru.py, or -> <release>/lm <output dir> [seconds]
Reference: github.com/ACE-Music/ACE-Music-V1-Flash @ 009c3c6b22ec88ce1309a5f461a0ed292bb120a1, weights ACE-Music/ACE-Music-V1-Flash @ 24af681c6be59f85cca8213a898de2e0b854ea04.
Needs a CUDA card with about 10 GB free.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if sys.argv[2] != "-":
    sys.path.insert(0, sys.argv[2])
import torch
from safetensors.torch import save_file
from transformers import DynamicCache

from acemusic.backend.pytorch import lm_transformers as reference

checkpoint, out, seconds = Path(sys.argv[3]), Path(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 12.0
out.mkdir(parents=True, exist_ok=True)
CAPTION = "An upbeat indie pop song with bright electric guitars, a driving drum groove and a clear female lead vocal."
LYRICS = "[Verse 1]\nMorning light on the window pane\nCoffee steam and the sound of rain\n\n[Chorus]\nWe are running, running to the sun\nEvery road we take has just begun\n"
TAIL = 48   # positions compared

runtime = reference.AceMusicFlashTransformersLM(checkpoint, device="cuda", dtype="bfloat16")
texts = [CAPTION, LYRICS, "<think>\nbpm: 120\ncaption: caf\u00e9 \u4e2d\u6587 \U0001f3b5  two  spaces\n</think>\n\n", "<|im_start|>user\n<|00000|><|32767|><|im_end|>", "keyscale: B\u266d major\ntimesignature: '4'\n"]
(out / "tokenizer.json").write_text(json.dumps([dict(text=t, ids=runtime.encode(t)) for t in texts]), encoding="utf-8")
state = {}
def emit(event, **fields):
    if event == "checkpoint":
        state.update(json.loads(json.dumps(fields["state"])))
    if event == "stage_end":
        print("stage", fields["stage"], fields["tokens"], "tokens", round(fields["seconds"], 2), "s")
torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()
runtime.run(dict(cancel="cancel", options=dict(seed=11, caption=CAPTION, lyrics=LYRICS, abc=False, music=True, duration=seconds)), emit)
print("song", round(time.perf_counter() - started, 2), "s, peak", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB allocated")
(out / "song.json").write_text(json.dumps(dict(caption=CAPTION, lyrics=LYRICS, plan=state["plan"], codes=state["music_tokens"], duration=state["condition"]["duration_seconds"])), encoding="utf-8")
print(state["plan"])
ids = state["prefix"] + state["ids"]
# The same song with a score: the prompt of that stage, the score, and the prompt of the music that follows it.
state.clear()
runtime.run(dict(cancel="cancel", options=dict(seed=11, caption=CAPTION, lyrics=LYRICS, abc=True, music=True, duration=seconds)), emit)
print(state["plan"], state["abc"], sep="\n")
score_ids = state["abc_prompt_ids"] + state["abc_tokens"]
(out / "score.json").write_text(json.dumps(dict(caption=CAPTION, lyrics=LYRICS, plan=state["plan"], score=state["abc"], prompt_ids=state["abc_prompt_ids"],
                                                score_ids=state["abc_tokens"], music_prompt_ids=state["prefix"], codes=state["music_tokens"])), encoding="utf-8")
keyword = runtime.cache_keyword
first = runtime.text_limit
result = {"ids": torch.tensor(ids, dtype=torch.int32), "score_ids": torch.tensor(score_ids, dtype=torch.int32)}

def logits(model, config, ids):
    with torch.inference_mode():
        tokens = torch.tensor([ids], device="cuda")
        full = model(input_ids=tokens, logits_to_keep=TAIL + 1).logits[0].float()
        cached = {keyword: DynamicCache(config=config), "use_cache": True, "logits_to_keep": 1}
        steps = [model(input_ids=tokens[:, :-TAIL], **cached).logits[0].float()]
        steps += [model(input_ids=tokens[:, i:i + 1], **cached).logits[0].float() for i in range(len(ids) - TAIL, len(ids))]
        return full.cpu(), torch.cat(steps).cpu()

bf16, bf16_steps = logits(runtime.model, runtime.config, ids)
score_bf16 = logits(runtime.model, runtime.config, score_ids)[0]
runtime.close()
del runtime
torch.cuda.empty_cache()
model, config = reference.load_looped_model(checkpoint, device="cuda", dtype=torch.float32)
model.to("cuda")
f32, f32_steps = logits(model, config, ids)
score_f32 = logits(model, config, score_ids)[0]
rel = lambda a, b: float(((a - b).square().sum() / b.square().sum()).sqrt())
print("relRMS over the music window: BF16 vs F32", rel(bf16[:, first:], f32[:, first:]), "BF16 steps vs F32 steps", rel(bf16_steps[:, first:], f32_steps[:, first:]),
      "F32 steps vs pass", rel(f32_steps[:, first:], f32[:, first:]), "argmax agreement BF16/F32", float((bf16.argmax(-1) == f32.argmax(-1)).float().mean()))
print("the score, BF16 vs F32", rel(score_bf16[:, :first], score_f32[:, :first]))
result.update(score_logits=score_f32[:, :first].contiguous(), music_logits=f32[:, first:].contiguous(), music_logits_bf16=bf16[:, first:].contiguous(), text_logits_last=f32[-1:].contiguous())
save_file(result, str(out / "lm_reference.safetensors"))
print(len(ids), "tokens")
