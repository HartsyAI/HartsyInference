"""Reference logits for Nanbeige4.3-3B, a torch transcription of modeling_nanbeige.py (checkpoint revision 2840e39d, read as data, never executed).

The released modeling file cannot be imported here (it needs transformers >= 4.48 and flash-attention utilities), so the stack is written out
the way NanbeigeModel.forward runs it: embed once, run the 22 Llama layers `loops` times over the same weights, RMS-normalise after every loop
unless skip_loop_final_norm, project with lm_head. Weights are the checkpoint's BF16 values widened to F32; all arithmetic is F32.

usage: python -I nanbeige_reference.py <model dir> <ids json> <out dir> [steps]
  ids json: {"prompts": {"name": [token ids]}}
  writes <out dir>/<name>.logits.bin (last-row logits of the prompt, F32 little endian), <name>.loops1.logits.bin (same with one loop),
  and nanbeige_reference.json (top tokens, greedy continuation, per-step log-probabilities, checkpoint and library versions).
"""
import json, math, os, sys, time
import torch
from safetensors import safe_open

model_dir, ids_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 8
torch.set_num_threads(max(1, os.cpu_count() // 2))
os.makedirs(out_dir, exist_ok=True)

cfg = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf8"))
L, H, NH, NKV, HD = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
EPS, THETA = cfg["rms_norm_eps"], float(cfg["rope_theta"])
weights_loss = cfg.get("loop_loss_weights") or []
LOOPS = len(weights_loss) + 1 if weights_loss else cfg.get("num_loops", 1)
SKIP = bool(cfg.get("skip_loop_final_norm", False))
assert cfg.get("rope_scaling") is None and not cfg.get("attention_bias") and cfg.get("hidden_act") == "silu" and cfg.get("pretraining_tp", 1) == 1

index = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
handles = {}
def get(name):
    f = index[name]
    if f not in handles:
        handles[f] = safe_open(os.path.join(model_dir, f), framework="pt")
    return handles[f].get_tensor(name)

t0 = time.time()
embed = get("model.embed_tokens.weight")          # BF16, kept as stored; rows widen on use
lm_head = get("lm_head.weight")
final_norm = get("model.norm.weight").float()
layers = []
for i in range(L):
    p = f"model.layers.{i}."
    layers.append({k: get(p + k + ".weight") for k in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                                    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm", "post_attention_layernorm"]})
print(f"loaded in {time.time() - t0:.0f}s, loops={LOOPS} skip_loop_final_norm={SKIP}", flush=True)

inv_freq = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.int64).float() / HD))

def rms(x, w):
    x = x.float()
    return w.float() * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))

def rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), dim=-1)

def lin(x, w):
    return x @ w.float().T

def forward(ids, loops):
    t = len(ids)
    h = embed[torch.tensor(ids)].float()
    pos = torch.arange(t).float()
    freqs = pos[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None, None], emb.sin()[None, None]
    mask = torch.full((t, t), float("-inf")).triu(1)
    for k in range(loops):
        for lw in layers:
            x = rms(h, lw["input_layernorm"])
            q = lin(x, lw["self_attn.q_proj"]).view(t, NH, HD).transpose(0, 1)[None]
            kk = lin(x, lw["self_attn.k_proj"]).view(t, NKV, HD).transpose(0, 1)[None]
            v = lin(x, lw["self_attn.v_proj"]).view(t, NKV, HD).transpose(0, 1)[None]
            q = q * cos + rotate_half(q) * sin
            kk = kk * cos + rotate_half(kk) * sin
            kk = kk.repeat_interleave(NH // NKV, dim=1)
            v = v.repeat_interleave(NH // NKV, dim=1)
            att = (q @ kk.transpose(2, 3)) / math.sqrt(HD) + mask
            att = torch.softmax(att.float(), dim=-1)
            o = (att @ v)[0].transpose(0, 1).reshape(t, NH * HD)
            h = h + lin(o, lw["self_attn.o_proj"])
            x = rms(h, lw["post_attention_layernorm"])
            m = torch.nn.functional.silu(lin(x, lw["mlp.gate_proj"])) * lin(x, lw["mlp.up_proj"])
            h = h + lin(m, lw["mlp.down_proj"])
        if not SKIP:
            h = rms(h, final_norm)
    if SKIP:
        h = rms(h, final_norm)
    return lin(h[-1:], lm_head)[0]

def top(logits, n=10):
    v, i = torch.topk(logits, n)
    return [{"id": int(a), "logit": float(b)} for a, b in zip(i, v)]

prompts = json.load(open(ids_path))["prompts"]
result = {"checkpoint": os.path.basename(os.path.normpath(model_dir)), "torch": torch.__version__, "loops": LOOPS, "skip_loop_final_norm": SKIP, "prompts": {}}
for name, ids in prompts.items():
    t1 = time.time()
    logits = forward(ids, LOOPS)
    logits.numpy().astype("<f4").tofile(os.path.join(out_dir, f"{name}.logits.bin"))
    one = forward(ids, 1)
    one.numpy().astype("<f4").tofile(os.path.join(out_dir, f"{name}.loops1.logits.bin"))
    seq, cont, scores = list(ids), [], []
    cur = logits
    for _ in range(steps):
        nxt = int(torch.argmax(cur))
        lp = torch.log_softmax(cur.double(), -1)
        scores.append({"id": nxt, "logprob": float(lp[nxt]), "top_logit": float(cur[nxt])})
        cont.append(nxt)
        seq.append(nxt)
        cur = forward(seq, LOOPS)
    result["prompts"][name] = {"ids": ids, "top": top(logits), "top_with_one_loop": top(one), "continuation": cont, "steps": scores,
                               "logit_min": float(logits.min()), "logit_max": float(logits.max()), "seconds": round(time.time() - t1, 1)}
    print(name, cont, f"{time.time() - t1:.0f}s", flush=True)
json.dump(result, open(os.path.join(out_dir, "nanbeige_reference.json"), "w", encoding="utf8"), indent=1)
