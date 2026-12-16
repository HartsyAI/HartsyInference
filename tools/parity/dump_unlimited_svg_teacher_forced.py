"""Teacher-forced forward of the Unlimited-SVG decoder over the prompt plus a given reply, one pass, no generation.

Reads the tower rows (`tower_output`) from a reference file written by dump_unlimited_svg_reference.py (upstream deepencoder.py, float32, same image),
builds the prompt `<bos> <image>*N " SVG:"` plus the forced reply tokens, runs the DeepseekV2 text model once over all of it and writes, for every
position that predicts a reply token: the top-5 token ids and logits, the logit of the forced token, and for every MoE layer the top-6 experts with
their routing probabilities and the gap between the 6th and 7th expert (the near-tie measure of the top-6 selection).

The decoder is the same standalone transcription as in dump_unlimited_svg_reference.py (softmax top-6 routing over 64 experts, two shared experts,
layer 0 dense, Llama attention with rotate_half rope), not the checkpoint repository's modeling file. dtype `bf16` keeps the weights as released and
does the arithmetic in bfloat16 the way the Hugging Face modules do (RMS norm, softmax and the router in float32); dtype `f32` widens each weight per use.

    python -I dump_unlimited_svg_teacher_forced.py <checkpoint dir> <reference.safetensors> <ids.txt> <bf16|f32> <out.safetensors> [swap_layer,swap_row]

ids.txt holds the forced reply tokens, comma separated. With `swap_layer,swap_row` the router of that decoder layer, at the reply row (0 = the position
that predicts the first reply token), takes the 7th expert instead of the 6th (with its own routing probability): the counterfactual of a top-6 tie
resolved the other way. The logits row of reply position 2 are written in full as `logits_row2`.
"""
import json
import math
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

checkpoint_dir, reference_path, ids_path, dtype_name, out_path = sys.argv[1:6]
SWAP = tuple(int(v) for v in sys.argv[6].split(",")) if len(sys.argv) > 6 else None
DT = torch.bfloat16 if dtype_name == "bf16" else torch.float32
torch.set_grad_enabled(False)
forced = [int(v) for v in open(ids_path).read().replace("\n", "").split(",") if v.strip()]

index = json.load(open(f"{checkpoint_dir}/model.safetensors.index.json"))
ckpt = safe_open(f"{checkpoint_dir}/" + sorted(set(index["weight_map"].values()))[0], framework="pt", device="cpu")
with safe_open(reference_path, framework="pt", device="cpu") as ref:
    tower = ref.get_tensor("tower_output").float()
    sha = ref.metadata().get("padded_sha256")

IMAGE_ID, BOS_ID = 128815, 0
SUFFIX = [125430, 28]
ids = [BOS_ID] + [IMAGE_ID] * tower.shape[0] + SUFFIX
hidden, heads, head_dim, layers, experts, top_k = 1280, 10, 128, 12, 64, 6
weights = {k: ckpt.get_tensor(k) for k in ckpt.keys()
           if k.startswith("model.layers.") or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")}
print(f"tower {tuple(tower.shape)} sha {sha}, prompt {len(ids)} + reply {len(forced)} tokens, dtype {dtype_name}", flush=True)


def lin(x, name):
    return F.linear(x, weights[name].to(DT))


def rms(x, name):
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return weights[name].to(DT) * x.to(dtype)


inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))


def rope(x, pos):
    freqs = torch.outer(pos.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[:, None, :].to(x.dtype), emb.sin()[:, None, :].to(x.dtype)
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


def mlp(x, prefix):
    return lin(F.silu(lin(x, prefix + ".gate_proj.weight")) * lin(x, prefix + ".up_proj.weight"), prefix + ".down_proj.weight")


routing = {}


def moe(x, prefix, layer):
    scores = F.softmax(F.linear(x.float(), weights[prefix + ".gate.weight"].float()), dim=-1, dtype=torch.float32)
    top7, top7_i = torch.topk(scores, k=top_k + 1, dim=-1, sorted=True)
    routing[layer] = (top7_i[:, :top_k].clone(), top7[:, :top_k].clone(), (top7[:, top_k - 1] - top7[:, top_k]).clone())
    top_w, top_i = top7[:, :top_k].clone(), top7_i[:, :top_k].clone()
    if SWAP is not None and layer == SWAP[0]:
        row = len(ids) - 1 + SWAP[1]
        top_i[row, top_k - 1], top_w[row, top_k - 1] = top7_i[row, top_k], top7[row, top_k]
    out = torch.zeros_like(x)
    for e in range(experts):
        token, slot = torch.where(top_i == e)
        if token.numel() == 0:
            continue
        out.index_add_(0, token, mlp(x[token], f"{prefix}.experts.{e}") * top_w[token, slot][:, None].to(x.dtype))
    return out + mlp(x, prefix + ".shared_experts")


def forward(x):
    t = x.shape[0]
    pos = torch.arange(t)
    mask = torch.arange(t)[None, :] > pos[:, None]
    for i in range(layers):
        t0 = time.time()
        p = f"model.layers.{i}"
        h = rms(x, p + ".input_layernorm.weight")
        q = lin(h, p + ".self_attn.q_proj.weight").view(t, heads, head_dim)
        k = lin(h, p + ".self_attn.k_proj.weight").view(t, heads, head_dim)
        v = lin(h, p + ".self_attn.v_proj.weight").view(t, heads, head_dim)
        q, k = rope(q, pos), rope(k, pos)
        scores = torch.einsum("thd,shd->hts", q, k) / math.sqrt(head_dim)
        scores = scores.masked_fill(mask[None], float("-inf"))
        attn = torch.einsum("hts,shd->thd", F.softmax(scores.float(), dim=-1).to(x.dtype), v).reshape(t, heads * head_dim)
        x = x + lin(attn, p + ".self_attn.o_proj.weight")
        h = rms(x, p + ".post_attention_layernorm.weight")
        x = x + (mlp(h, p + ".mlp") if i == 0 else moe(h, p + ".mlp", i))
        print(f"layer {i} {time.time() - t0:.1f}s", flush=True)
    return rms(x, "model.norm.weight")


all_ids = ids + forced[:-1]
embeds = weights["model.embed_tokens.weight"].to(DT)[torch.tensor(all_ids)].clone()
embeds[1:1 + tower.shape[0]] = tower.to(DT)
final = forward(embeds)
first = len(ids) - 1                       # the position of the last prompt token predicts forced[0]
rows = final[first:first + len(forced)]
logits = lin(rows, "lm_head.weight").float()
top5, top5_i = torch.topk(logits, 5, dim=-1)
forced_t = torch.tensor(forced)
tensors = {
    "logits_row2": logits[2].contiguous(),
    "top5_logits": top5.contiguous(), "top5_ids": top5_i.contiguous(),
    "forced_logit": logits[torch.arange(len(forced)), forced_t].contiguous(), "forced_ids": forced_t,
}
moe_layers = sorted(routing)
sel = slice(first, first + len(forced))
tensors["route_ids"] = torch.stack([routing[i][0][sel] for i in moe_layers]).contiguous()      # [L, P, 6]
tensors["route_prob"] = torch.stack([routing[i][1][sel] for i in moe_layers]).contiguous()
tensors["route_gap"] = torch.stack([routing[i][2][sel] for i in moe_layers]).contiguous()      # [L, P]
save_file(tensors, out_path, metadata={"dtype": dtype_name, "padded_sha256": str(sha), "positions": str(len(forced))})
print("wrote", out_path)
