"""Reference stages of baidu/Unlimited-SVG on one image, from the real checkpoint, for the parity tests.

The vision tower is the upstream `deepencoder.py` (pinned revision cc45db73, MIT) loaded as it is, with only `easydict` replaced by a 10-line
stand-in (the package is not installed). The decoder is a small standalone transcription of the DeepseekV2 text model with MLA off, as
`modeling_deepseekv2.py` runs it in this checkpoint (Llama attention with rotate_half rope at theta 10000, softmax top-6 routing over 64 experts
with no renormalisation, two always-on shared experts, layer 0 dense), because the upstream file needs the transformers version it was written
for. Nothing from the checkpoint repository is executed except `deepencoder.py`, which was read first.

Everything runs in float32 on the CPU: BF16 weights are widened per use. Written to the output file:
    tower_output    [N, 1280]   the laid-out vision rows (what replaces the image placeholders)
    sam_output      [1, g*g, 1024], clip_output [1, 1+g*g, 1024]   the two towers' outputs
    layer_<i>       [T, 1280]   the decoder's hidden state after layers 0, 1 and the last, on the prefill
    prefill_logits  [vocab]     logits after the last prompt token
    step_logits     [steps, vocab]  logits of every greedy decode step, step 0 being prefill_logits
    tokens          [steps]     the greedy tokens (int64), each step_logits row's argmax
Metadata: the SHA-256 of the padded RGB image, the prompt ids and the image size.

    python -I tools/parity/dump_unlimited_svg_reference.py <deepencoder.py> <checkpoint dir> <image> <size> <out.safetensors> [steps] [query_chunk]

`steps` 0 stops after the tower (no decoder, so about 2 GB of memory instead of 13 GB). `query_chunk` N replaces upstream's `Attention.forward` with the
same computation done N query rows at a time: upstream builds the bias of every query against every key at once (12 heads x 16384 x 16384 floats, about
13 GB with its temporaries at 2048 px), which does not fit a 16 GB machine. The chunked version calls upstream's own `add_decomposed_rel_pos` for all queries
(the small part), then for each slice of queries adds `rel_h + rel_w` and runs `scaled_dot_product_attention` over all keys, so every softmax row is the same
arithmetic as upstream's. At 1024 px it was checked against the unchanged upstream (see the C# tests' README note / PR text).
"""
import hashlib
import importlib.util
import json
import math
import sys
import types
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import save_file

deepencoder_path, checkpoint_dir, image_path, size_arg, out_path = sys.argv[1:6]
size = int(size_arg)
steps = int(sys.argv[6]) if len(sys.argv) > 6 else 16
query_chunk = int(sys.argv[7]) if len(sys.argv) > 7 else 0
torch.set_grad_enabled(False)


class AttrDict(dict):
    __getattr__ = dict.get

    def __setattr__(self, key, value):
        self[key] = value


sys.modules["easydict"] = types.SimpleNamespace(EasyDict=AttrDict)
spec = importlib.util.spec_from_file_location("deepencoder", deepencoder_path)
de = importlib.util.module_from_spec(spec)
spec.loader.exec_module(de)

if query_chunk > 0:
    def chunked_forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        rel_h, rel_w = None, None
        if self.use_rel_pos:
            rel_h, rel_w = de.add_decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
        q = q.view(B, self.num_heads, H * W, -1)
        k = k.view(B, self.num_heads, H * W, -1)
        v = v.view(B, self.num_heads, H * W, -1)
        if self.use_rel_pos:
            rel_h = rel_h.view(B, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))
            rel_w = rel_w.view(B, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))
            pieces = []
            for start in range(0, H * W, query_chunk):
                stop = min(start + query_chunk, H * W)
                bias = (rel_h[:, :, start:stop] + rel_w[:, :, start:stop]).view(B, self.num_heads, stop - start, rel_h.size(3) * rel_w.size(4))
                pieces.append(torch.nn.functional.scaled_dot_product_attention(q[:, :, start:stop], k, v, attn_mask=bias))
            x = torch.cat(pieces, dim=2)
        else:
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)

    de.Attention.forward = chunked_forward
    print(f"upstream Attention.forward replaced by the query-chunked version ({query_chunk} rows)", flush=True)

index = json.load(open(f"{checkpoint_dir}/model.safetensors.index.json"))
shard = f"{checkpoint_dir}/" + sorted(set(index["weight_map"].values()))[0]
ckpt = safe_open(shard, framework="pt", device="cpu")


def load_prefixed(module, prefix):
    state = {k[len(prefix):]: ckpt.get_tensor(k).float() for k in ckpt.keys() if k.startswith(prefix)}
    result = module.load_state_dict(state, strict=False)
    print(f"{prefix}: missing {result.missing_keys[:6]} unexpected {result.unexpected_keys[:6]}", flush=True)
    return module


# ---- image: flatten alpha, pad to a square with the mean colour, normalise with mean/std 0.5 (README's inference path)
image = Image.open(image_path)
if image.mode in ("RGBA", "LA", "P"):
    image = image.convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    image = Image.alpha_composite(background, image)
image = ImageOps.exif_transpose(image).convert("RGB")
padded = ImageOps.pad(image, (size, size), color=(127, 127, 127))
padded_sha = hashlib.sha256(padded.tobytes()).hexdigest()
pixels = (torch.from_numpy(np.asarray(padded, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0 - 0.5) / 0.5
pixels = pixels.unsqueeze(0)

# ---- vision tower
t0 = time.time()
sam = load_prefixed(de.build_sam_vit_b(), "model.sam_model.").float().eval()
clip = load_prefixed(de.build_clip_l(), "model.vision_model.").float().eval()
sam_out = sam(pixels)                                        # [1, 1024, g, g]
clip_out = clip(pixels, sam_out)                             # [1, 1 + g*g, 1024]
features = torch.cat((clip_out[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)
projector = nn.Linear(2048, 1280)
projector.weight.copy_(ckpt.get_tensor("model.projector.layers.weight").float())
projector.bias.copy_(ckpt.get_tensor("model.projector.layers.bias").float())
projected = projector(features)
_, hw, n_dim = projected.shape
side = int(math.sqrt(hw))
rows = projected.view(side, side, n_dim)
rows = torch.cat([rows, ckpt.get_tensor("model.image_newline").float()[None, None, :].expand(side, 1, n_dim)], dim=1).view(-1, n_dim)
tower = torch.cat([rows, ckpt.get_tensor("model.view_seperator").float()[None, :]], dim=0)
print(f"tower {tuple(tower.shape)} in {time.time() - t0:.1f}s", flush=True)
del sam, clip
if steps == 0:
    save_file({"tower_output": tower.contiguous()}, out_path, metadata={"padded_sha256": padded_sha, "image_size": str(size),
                                                                     "source": "baidu/Unlimited-SVG@cc45db73", "query_chunk": str(query_chunk)})
    sys.exit(0)

# ---- decoder
IMAGE_ID, BOS_ID = 128815, 0
SUFFIX = [125430, 28]                       # tokenizer ids of " SVG:" (checked against the tokenizers library in the C# tests)
ids = [BOS_ID] + [IMAGE_ID] * tower.shape[0] + SUFFIX
hidden, heads, head_dim, layers, experts, top_k = 1280, 10, 128, 12, 64, 6


def W(name):
    return ckpt.get_tensor(name)            # bf16, widened per use


weights = {}
for k in ckpt.keys():
    if k.startswith("model.layers.") or k in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        weights[k] = ckpt.get_tensor(k)


def lin(x, name):
    return F.linear(x, weights[name].float())


def rms(x, name):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weights[name].float()


inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))


def rope(x, pos):                           # x [T, heads, head_dim]; Llama rotate_half
    freqs = torch.outer(pos.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


def mlp(x, prefix):
    return lin(F.silu(lin(x, prefix + ".gate_proj.weight")) * lin(x, prefix + ".up_proj.weight"), prefix + ".down_proj.weight")


def moe(x, prefix):
    scores = F.softmax(F.linear(x.float(), weights[prefix + ".gate.weight"].float()), dim=-1, dtype=torch.float32)
    top_w, top_i = torch.topk(scores, k=top_k, dim=-1, sorted=False)
    out = torch.zeros_like(x)
    for e in range(experts):
        token, slot = torch.where(top_i == e)
        if token.numel() == 0:
            continue
        out.index_add_(0, token, mlp(x[token], f"{prefix}.experts.{e}") * top_w[token, slot][:, None])
    return out + mlp(x, prefix + ".shared_experts")


def forward(x, pos0, cache, taps=None):
    t = x.shape[0]
    pos = torch.arange(pos0, pos0 + t)
    for i in range(layers):
        p = f"model.layers.{i}"
        h = rms(x, p + ".input_layernorm.weight")
        q = lin(h, p + ".self_attn.q_proj.weight").view(t, heads, head_dim)
        k = lin(h, p + ".self_attn.k_proj.weight").view(t, heads, head_dim)
        v = lin(h, p + ".self_attn.v_proj.weight").view(t, heads, head_dim)
        q, k = rope(q, pos), rope(k, pos)
        if cache[i] is not None:
            k = torch.cat([cache[i][0], k], dim=0)
            v = torch.cat([cache[i][1], v], dim=0)
        cache[i] = (k, v)
        total = k.shape[0]
        scores = torch.einsum("thd,shd->hts", q, k) / math.sqrt(head_dim)
        mask = torch.arange(total)[None, :] > (pos0 + torch.arange(t))[:, None]
        scores = scores.masked_fill(mask[None], float("-inf"))
        attn = torch.einsum("hts,shd->thd", F.softmax(scores, dim=-1), v).reshape(t, heads * head_dim)
        x = x + lin(attn, p + ".self_attn.o_proj.weight")
        h = rms(x, p + ".post_attention_layernorm.weight")
        x = x + (mlp(h, p + ".mlp") if i == 0 else moe(h, p + ".mlp"))
        if taps is not None and i in (0, 1, layers - 1):
            taps[f"layer_{i}"] = x.clone()
    return rms(x, "model.norm.weight")


embeds = weights["model.embed_tokens.weight"].float()[torch.tensor(ids)]
embeds[1:1 + tower.shape[0]] = tower
cache = [None] * layers
taps = {}
t0 = time.time()
final = forward(embeds, 0, cache, taps)
logits = lin(final[-1:], "lm_head.weight")[0]
print(f"prefill {len(ids)} tokens in {time.time() - t0:.1f}s", flush=True)
step_logits, tokens = [logits], [int(logits.argmax())]
for s in range(1, steps):
    x = weights["model.embed_tokens.weight"].float()[tokens[-1]][None]
    out = forward(x, len(ids) + s - 1, cache)
    step_logits.append(lin(out, "lm_head.weight")[0])
    tokens.append(int(step_logits[-1].argmax()))
    print(f"step {s} token {tokens[-1]}", flush=True)

tensors = {
    "tower_output": tower.contiguous(), "sam_output": sam_out.flatten(2).permute(0, 2, 1).contiguous(), "clip_output": clip_out.contiguous(),
    "prefill_logits": logits.contiguous(), "step_logits": torch.stack(step_logits).contiguous(), "tokens": torch.tensor(tokens, dtype=torch.int64),
}
tensors.update({k: v.contiguous() for k, v in taps.items()})
save_file(tensors, out_path, metadata={"padded_sha256": padded_sha, "prompt_ids": json.dumps(ids), "image_size": str(size),
                                         "source": "baidu/Unlimited-SVG@cc45db73"})
print("wrote", out_path, "padded sha", padded_sha)
