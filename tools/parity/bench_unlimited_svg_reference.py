"""Speed and token baseline of baidu/Unlimited-SVG on the GPU, in bfloat16, to set beside the engine's own run.

Same pieces as dump_unlimited_svg_reference.py (the upstream `deepencoder.py` at cc45db73 for the tower, a standalone transcription of the DeepseekV2
text model with MLA off for the decoder), but on CUDA with bfloat16 weights as the model card runs it, greedy, with a preallocated KV cache and
scaled-dot-product attention. Times the tower, the prefill and the decode separately and records peak device memory. Writes the generated token ids and
the decoded text so the engine's reply can be compared with it. The tower's weights are freed before the decode, as the decoder needs the room on a 12 GB card.

    python -I tools/parity/bench_unlimited_svg_reference.py <deepencoder.py> <checkpoint dir> <image> <size> <out.json> <max new tokens>
"""
import hashlib
import importlib.util
import json
import math
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open

deepencoder_path, checkpoint_dir, image_path, size_arg, out_path, max_new_arg = sys.argv[1:7]
size, max_new = int(size_arg), int(max_new_arg)
torch.set_grad_enabled(False)
DEV, DT = "cuda", torch.bfloat16


class AttrDict(dict):
    __getattr__ = dict.get

    def __setattr__(self, key, value):
        self[key] = value


sys.modules["easydict"] = types.SimpleNamespace(EasyDict=AttrDict)
spec = importlib.util.spec_from_file_location("deepencoder", deepencoder_path)
de = importlib.util.module_from_spec(spec)
spec.loader.exec_module(de)

index = json.load(open(f"{checkpoint_dir}/model.safetensors.index.json"))
shard = f"{checkpoint_dir}/" + sorted(set(index["weight_map"].values()))[0]
ckpt = safe_open(shard, framework="pt", device="cpu")


def load_prefixed(module, prefix):
    state = {k[len(prefix):]: ckpt.get_tensor(k) for k in ckpt.keys() if k.startswith(prefix)}
    result = module.load_state_dict(state, strict=False)
    print(f"{prefix}: missing {result.missing_keys[:6]} unexpected {result.unexpected_keys[:6]}", flush=True)
    return module.to(DEV, DT).eval()


image = Image.open(image_path)
if image.mode in ("RGBA", "LA", "P"):
    image = Image.alpha_composite(Image.new("RGBA", image.size, (255, 255, 255, 255)), image.convert("RGBA"))
image = ImageOps.exif_transpose(image).convert("RGB")
padded = ImageOps.pad(image, (size, size), color=(127, 127, 127))
pixels = (torch.from_numpy(np.asarray(padded, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0 - 0.5) / 0.5
pixels = pixels.unsqueeze(0).to(DEV, DT)


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


torch.cuda.reset_peak_memory_stats()
t0 = sync()
sam = load_prefixed(de.build_sam_vit_b(), "model.sam_model.")
clip = load_prefixed(de.build_clip_l(), "model.vision_model.")
projector = nn.Linear(2048, 1280).to(DEV, DT)
projector.weight.copy_(ckpt.get_tensor("model.projector.layers.weight"))
projector.bias.copy_(ckpt.get_tensor("model.projector.layers.bias"))
tower_load = sync() - t0

t0 = sync()
sam_out = sam(pixels)
clip_out = clip(pixels, sam_out)
features = torch.cat((clip_out[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)
projected = projector(features)
_, hw, n_dim = projected.shape
side = int(math.sqrt(hw))
rows = projected.view(side, side, n_dim)
newline = ckpt.get_tensor("model.image_newline").to(DEV, DT)
rows = torch.cat([rows, newline[None, None, :].expand(side, 1, n_dim)], dim=1).view(-1, n_dim)
tower = torch.cat([rows, ckpt.get_tensor("model.view_seperator").to(DEV, DT)[None, :]], dim=0)
tower_seconds = sync() - t0
tower_peak = torch.cuda.max_memory_allocated()
print(f"tower {tuple(tower.shape)}: load {tower_load:.1f}s run {tower_seconds:.2f}s peak {tower_peak / 2**30:.2f} GiB", flush=True)
del sam, clip, projector, sam_out, clip_out, features, projected, rows
torch.cuda.empty_cache()

IMAGE_ID, BOS_ID, EOS_ID = 128815, 0, 1
SUFFIX = [125430, 28]
ids = [BOS_ID] + [IMAGE_ID] * tower.shape[0] + SUFFIX
hidden, heads, head_dim, layers, experts, top_k = 1280, 10, 128, 12, 64, 6
t0 = sync()
weights = {k: ckpt.get_tensor(k).to(DEV) for k in ckpt.keys()
           if k.startswith("model.layers.") or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight")}
decoder_load = sync() - t0
print(f"decoder load {decoder_load:.1f}s", flush=True)


def lin(x, name):
    return F.linear(x, weights[name])


def rms(x, name):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * weights[name].float()).to(DT)


inv_freq = (1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))).to(DEV)


def rope(x, pos):
    freqs = torch.outer(pos.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[:, None, :].to(DT), emb.sin()[:, None, :].to(DT)
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def mlp(x, prefix):
    return lin(F.silu(lin(x, prefix + ".gate_proj.weight")) * lin(x, prefix + ".up_proj.weight"), prefix + ".down_proj.weight")


def moe(x, prefix):
    scores = F.softmax(F.linear(x.float(), weights[prefix + ".gate.weight"].float()), dim=-1, dtype=torch.float32)
    top_w, top_i = torch.topk(scores, k=top_k, dim=-1, sorted=False)
    out = torch.zeros_like(x)
    for e in top_i.unique().tolist():
        token, slot = torch.where(top_i == e)
        out.index_add_(0, token, mlp(x[token], f"{prefix}.experts.{e}") * top_w[token, slot][:, None].to(DT))
    return out + mlp(x, prefix + ".shared_experts")


capacity = len(ids) + max_new + 1
cache_k = [torch.zeros(capacity, heads, head_dim, dtype=DT, device=DEV) for _ in range(layers)]
cache_v = [torch.zeros(capacity, heads, head_dim, dtype=DT, device=DEV) for _ in range(layers)]


def forward(x, pos0):
    t = x.shape[0]
    pos = torch.arange(pos0, pos0 + t, device=DEV)
    for i in range(layers):
        p = f"model.layers.{i}"
        h = rms(x, p + ".input_layernorm.weight")
        q = lin(h, p + ".self_attn.q_proj.weight").view(t, heads, head_dim)
        k = lin(h, p + ".self_attn.k_proj.weight").view(t, heads, head_dim)
        v = lin(h, p + ".self_attn.v_proj.weight").view(t, heads, head_dim)
        q, k = rope(q, pos), rope(k, pos)
        cache_k[i][pos0:pos0 + t] = k
        cache_v[i][pos0:pos0 + t] = v
        total = pos0 + t
        qh = q.transpose(0, 1)[None]
        kh = cache_k[i][:total].transpose(0, 1)[None]
        vh = cache_v[i][:total].transpose(0, 1)[None]
        if t > 1:
            attn = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        else:
            attn = F.scaled_dot_product_attention(qh, kh, vh)
        x = x + lin(attn[0].transpose(0, 1).reshape(t, heads * head_dim), p + ".self_attn.o_proj.weight")
        h = rms(x, p + ".post_attention_layernorm.weight")
        x = x + (mlp(h, p + ".mlp") if i == 0 else moe(h, p + ".mlp"))
    return rms(x, "model.norm.weight")


embed = weights["model.embed_tokens.weight"]
embeds = embed[torch.tensor(ids, device=DEV)].clone()
embeds[1:1 + tower.shape[0]] = tower
t0 = sync()
final = forward(embeds, 0)
token = int(lin(final[-1:], "lm_head.weight")[0].argmax())
prefill_seconds = sync() - t0
print(f"prefill {len(ids)} tokens in {prefill_seconds:.2f}s", flush=True)
tokens = [token]
t0 = sync()
while tokens[-1] != EOS_ID and len(tokens) < max_new:
    out = forward(embed[tokens[-1]][None], len(ids) + len(tokens) - 1)
    tokens.append(int(lin(out, "lm_head.weight")[0].argmax()))
    if len(tokens) % 500 == 0:
        print(f"{len(tokens)} tokens, {(len(tokens) - 1) / (sync() - t0):.1f} tok/s", flush=True)
decode_seconds = sync() - t0
generated = tokens[:-1] if tokens[-1] == EOS_ID else tokens
peak = torch.cuda.max_memory_allocated()
result = {
    "image_size": size, "prompt_tokens": len(ids), "tokens": tokens, "stopped_on_eos": tokens[-1] == EOS_ID,
    "tower_load_s": tower_load, "tower_s": tower_seconds, "decoder_load_s": decoder_load, "prefill_s": prefill_seconds,
    "decode_s": decode_seconds, "decode_tok_s": (len(tokens) - 1) / decode_seconds if decode_seconds > 0 else None,
    "peak_alloc_gib": peak / 2**30, "tower_peak_gib": tower_peak / 2**30, "padded_sha256": hashlib.sha256(padded.tobytes()).hexdigest(),
}
json.dump(result, open(out_path, "w"))
print(json.dumps({k: v for k, v in result.items() if k != "tokens"}))
