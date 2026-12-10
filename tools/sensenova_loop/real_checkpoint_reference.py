"""Layerwise reference run of the real SenseNova-Loop-9B checkpoint under the checkpoint's own modeling code, for a machine that cannot
hold the 19 GB of BF16 weights in RAM.

The model is built on the meta device. A forward pre-hook loads one physical layer's tensors from the safetensors shards just before
that layer runs, and a forward hook drops them again, so about one layer (0.5 GB in BF16, 1 GB in FP32) is resident at a time; the
looped layers 4-27 are read once per visit. The embedding rows of the prompt are read by slice, and the lm_head is applied in row
chunks. Everything else is the checkpoint's `SenseNovaLoopTextModel.forward` (masks, M-RoPE with YaRN, the loop plan, the mHC routers).

Usage: python real_checkpoint_reference.py <release dir> <output dir> <bf16|f32> [prompt-file]
Release: sensenova/SenseNova-Loop-9B @ 3cc220e9c14bd7a74813c1299765e22147b1a3d5. Needs torch, transformers 5.18.0, safetensors.
Writes <output dir>/reference_<dtype>.safetensors (input_ids, per-visit hidden states, final normed hidden, all-position logits) and
reference_<dtype>.json (rendered prompt, timing, library versions).
"""
import importlib.util, json, sys, time
from pathlib import Path
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file

release, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[mode]
torch.set_num_threads(max(1, torch.get_num_threads()))

spec = importlib.util.spec_from_file_location("modeling_sensenova_loop", release / "modeling_sensenova_loop.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if not hasattr(mod.hf, "Qwen3_5ModelOutputWithPast"):
    mod.hf.Qwen3_5ModelOutputWithPast = mod.hf.BaseModelOutputWithPast

cfg = json.load(open(release / "config.json"))
config = mod.SenseNovaLoopConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "auto_map")})

index = json.load(open(release / "model.safetensors.index.json"))["weight_map"]
handles = {}


def handle(shard):
    if shard not in handles:
        handles[shard] = safe_open(str(release / shard), framework="pt")
    return handles[shard]


def tensor(name):
    return handle(index[name]).get_tensor(name)


def cast(t):
    """BF16 run: the stored dtype (BF16 weights, FP32 routers). F32 run: everything widened."""
    return t.float() if mode == "f32" else t


# Prompt: a short passage and a question through the checkpoint's own chat template, thinking off (the template's empty think block).
tok = transformers.AutoTokenizer.from_pretrained(str(release))
passage = ("The Moon orbits the Earth about every 27.3 days, but the time from one full Moon to the next is nearer 29.5 days, because the Earth "
           "also moves around the Sun while the Moon circles it. Tides follow the Moon: water bulges toward it and on the far side of the planet.")
if len(sys.argv) > 4:
    passage = Path(sys.argv[4]).read_text(encoding="utf-8")
messages = [{"role": "user", "content": passage + "\n\nExplain in two sentences why there are two high tides a day."}]
rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids
print("tokens", ids.shape[1], flush=True)

default = torch.get_default_dtype()
torch.set_default_dtype(dtype)
with torch.device("meta"):
    model = mod.SenseNovaLoopForConditionalGeneration(config)
text = model.model.language_model
rotary_cls = type(text.rotary_emb)
torch.set_default_dtype(default)
text.rotary_emb = rotary_cls(config=text.config)          # real buffers; everything else stays on meta


class Rows(torch.nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.rows = rows

    def forward(self, input_ids):
        return self.rows[None]


emb_slice = handle(index["model.language_model.embed_tokens.weight"]).get_slice("model.language_model.embed_tokens.weight")
rows = torch.stack([emb_slice[int(i):int(i) + 1][0] for i in ids[0]]).to(dtype)
text.embed_tokens = Rows(rows)
text.norm.load_state_dict({"weight": cast(tensor("model.language_model.norm.weight"))}, assign=True)

loads = [0]
t0 = time.time()
for phys, layer in enumerate(text.layers):
    prefix = f"model.language_model.layers.{phys}."

    def pre(module, args, kwargs, prefix=prefix, phys=phys):
        sd = {k[len(prefix):]: cast(tensor(k)) for k in index if k.startswith(prefix)}
        module.load_state_dict(sd, assign=True, strict=True)
        loads[0] += 1
        print(f"{time.time() - t0:7.1f}s load layer {phys} (#{loads[0]})", flush=True)

    def post(module, args, kwargs, output):
        module.to("meta")   # keeps each shape, so a later visit loads into it again
        return output

    layer.register_forward_pre_hook(pre, with_kwargs=True)
    layer.register_forward_hook(post, with_kwargs=True)

with torch.no_grad():
    res = text(input_ids=ids, use_cache=False, output_hidden_states=True)
final = res.last_hidden_state[0].float()
states = {f"hidden_{i:02d}": h[0].float().contiguous() for i, h in enumerate(res.hidden_states[:-1])}
print("forward done", time.time() - t0, flush=True)

# lm_head by row chunks: all-position logits for the prompt.
head = handle(index["lm_head.weight"]).get_slice("lm_head.weight")
vocab = head.get_shape()[0]
logits = torch.empty(ids.shape[1], vocab, dtype=torch.float32)
step = 8192
for start in range(0, vocab, step):
    w = head[start:min(start + step, vocab)].to(dtype)
    logits[:, start:start + w.shape[0]] = (final.to(dtype) @ w.T).float()

out.mkdir(parents=True, exist_ok=True)
save_file({"input_ids": ids[0].to(torch.int32).contiguous(), "final_hidden": final.contiguous(), "logits": logits, **states},
          str(out / f"reference_{mode}.safetensors"))
json.dump({"release": "sensenova/SenseNova-Loop-9B@3cc220e9c14bd7a74813c1299765e22147b1a3d5", "dtype": mode, "rendered_prompt": rendered,
           "tokens": int(ids.shape[1]), "layer_loads": loads[0], "seconds": time.time() - t0, "torch": torch.__version__,
           "transformers": transformers.__version__, "top1_last": int(logits[-1].argmax())},
          open(out / f"reference_{mode}.json", "w"), indent=1)
print("top1 last", int(logits[-1].argmax()), "saved", flush=True)
