"""One teacher-forced pass of the RELEASED decoder code (modeling_deepseekv2.py of the checkpoint repository, transformers 4.46.3 as it names),
float32 CPU or bfloat16, over the same prompt rows as tf.py. Writes top5 ids/logits for every reply position.

    python -I dump_unlimited_svg_released_decoder.py <checkpoint dir> <reference.safetensors> <ids.txt> <bf16|f32> <out.safetensors>
"""
import json, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file
sys.path.insert(0, "/work/pkg")  # a package folder holding the checkpoint repository modeling_deepseekv2.py and configuration_deepseek_v2.py
from usvgpkg.configuration_deepseek_v2 import DeepseekV2Config
from usvgpkg.modeling_deepseekv2 import DeepseekV2ForCausalLM

ckdir, refp, idsp, dn, outp = sys.argv[1:6]
DT = torch.bfloat16 if dn == "bf16" else torch.float32
torch.set_grad_enabled(False)
cfg = json.load(open(f"{ckdir}/config.json"))["language_config"]
cfg = {k: v for k, v in cfg.items() if k not in ("architectures", "auto_map")}
config = DeepseekV2Config(**cfg)
config._attn_implementation = "eager"
config.torch_dtype = DT
forced = [int(v) for v in open(idsp).read().replace("\n", "").split(",") if v.strip()]
with safe_open(refp, framework="pt", device="cpu") as r:
    tower = r.get_tensor("tower_output").float()
with torch.device("meta"):
    model = DeepseekV2ForCausalLM(config)
index = json.load(open(f"{ckdir}/model.safetensors.index.json"))
ck = safe_open(f"{ckdir}/" + sorted(set(index["weight_map"].values()))[0], framework="pt", device="cpu")
sd = {k: ck.get_tensor(k).to(DT) for k in ck.keys() if k.startswith("model.layers.") or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")}
missing = set(model.state_dict().keys()) - set(sd)
print("missing", sorted(missing)[:5], len(missing), flush=True)
model.load_state_dict(sd, strict=False, assign=True)
model = model.to(DT).eval()
# the rotary tables were built on the meta device: make fresh ones on the CPU, then refuse any tensor that is still meta
for layer in model.model.layers:
    layer.self_attn.rotary_emb = type(layer.self_attn.rotary_emb)(config=config)
left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == "meta"]
assert not left, left[:5]
IMAGE_ID, BOS = 128815, 0
ids = [BOS] + [IMAGE_ID] * tower.shape[0] + [125430, 28] + forced
t = torch.tensor([ids])
emb = model.model.embed_tokens(t)
emb[0, 1:1 + tower.shape[0]] = tower.to(emb.dtype)
t0 = time.time()
out = model(inputs_embeds=emb, use_cache=False)
logits = out.logits[0, len(ids) - len(forced) - 1:len(ids) - 1].float()
print(f"forward {time.time() - t0:.1f}s logits {tuple(logits.shape)}", flush=True)
v, i = logits.topk(5, dim=-1)
save_file({"top5_ids": i.to(torch.int64).contiguous(), "top5_logits": v.contiguous(), "logits_row2": logits[2].contiguous()}, outp)
print("wrote", outp)
