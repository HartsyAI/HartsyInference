"""Pure-torch DiT reference for the tiny Ming fixtures, re-implemented from upstream lines.

Why this exists: upstream diffusion/transformer.py cannot run against the installed diffusers 0.35.1, because its
attention calls diffusers.models.attention_dispatch.dispatch_attention_fn(..., backend=, parallel_config=) from
diffusers 0.36. Shimming that call would replace attention math, which the shim rules forbid. So the fixture
reference below re-expresses the upstream forward line by line with plain torch ops. It loads the same parameter
names as upstream DiffusionTransformer (the module is constructed from the upstream class, only for its state dict).
Every fixture produced here is marked "re-implemented, not upstream-executed" in meta.json.

Batch size 1 only (the fixtures use one sample). Line references are to diffusion/transformer.py at the pinned SHA.
"""
import math

import torch
import torch.nn.functional as F

ADALN_EMBED_DIM = 256   # transformer.py:36
SEQ_MULTI_OF = 32       # transformer.py:37


def rms(x, weight, eps):
    # diffusers RMSNorm math (x * rsqrt(mean(x^2) + eps) * weight), float32 accumulate
    var = x.float().pow(2).mean(-1, keepdim=True)
    return (x.float() * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)


def rope_tables(axes_dims, axes_lens, theta):
    # transformer.py:276-286 RopeEmbedder.precompute_freqs_cis
    tables = []
    for d, e in zip(axes_dims, axes_lens):
        freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
        timestep = torch.arange(e, dtype=torch.float64)
        f = torch.outer(timestep, freqs).float()
        tables.append(torch.polar(torch.ones_like(f), f).to(torch.complex64))
    return tables


def rope(ids, tables):
    # transformer.py:288-305 RopeEmbedder.__call__
    return torch.cat([tables[i][ids[:, i]] for i in range(len(tables))], dim=-1)


def coord_grid(size, start):
    # transformer.py:446-452 create_coordinate_grid, flattened as .flatten(0, 2)
    axes = [torch.arange(x0, x0 + span, dtype=torch.int32) for x0, span in zip(start, size)]
    grids = torch.meshgrid(axes, indexing="ij")
    return torch.stack(grids, dim=-1).flatten(0, 2)


def attention(sd, pre, h, mask, freqs, heads):
    # transformer.py:90-152 SingleStreamAttentionProcessor with diffusers Attention(qk_norm="rms_norm", eps=1e-5)
    b, s, dim = h.shape
    hd = dim // heads
    q = (h @ sd[pre + "attention.to_q.weight"].T).unflatten(-1, (heads, hd))
    k = (h @ sd[pre + "attention.to_k.weight"].T).unflatten(-1, (heads, hd))
    v = (h @ sd[pre + "attention.to_v.weight"].T).unflatten(-1, (heads, hd))
    q = rms(q, sd[pre + "attention.norm_q.weight"], 1e-5)   # transformer.py:107-110
    k = rms(k, sd[pre + "attention.norm_k.weight"], 1e-5)

    def rot(x):                                             # transformer.py:113-118
        xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        f = freqs.unsqueeze(2)
        return torch.view_as_real(xc * f).flatten(3).to(x.dtype)

    q, k = rot(q), rot(k)                                   # transformer.py:120-126
    m = mask[:, None, None, :]                              # transformer.py:129-130, bool, True = attend
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=m)
    o = o.transpose(1, 2).flatten(2, 3)                     # transformer.py:145
    return o @ sd[pre + "attention.to_out.0.weight"].T     # transformer.py:148


def ffn(sd, pre, x):
    # transformer.py:155-166 FeedForward: w2(silu(w1 x) * w3 x)
    return F.linear(F.silu(F.linear(x, sd[pre + "feed_forward.w1.weight"])) * F.linear(x, sd[pre + "feed_forward.w3.weight"]),
                    sd[pre + "feed_forward.w2.weight"])


def block(sd, pre, x, mask, freqs, adaln, heads, modulation):
    # transformer.py:212-241 TransformerBlock.forward
    if modulation:
        mod = F.linear(adaln, sd[pre + "adaLN_modulation.0.weight"], sd[pre + "adaLN_modulation.0.bias"])
        s_msa, g_msa, s_mlp, g_mlp = mod.unsqueeze(1).chunk(4, dim=2)   # transformer.py:221
        g_msa, g_mlp = g_msa.tanh(), g_mlp.tanh()                        # :222
        s_msa, s_mlp = 1.0 + s_msa, 1.0 + s_mlp                          # :223
        a = attention(sd, pre, rms(x, sd[pre + "attention_norm1.weight"], 1e-5) * s_msa, mask, freqs, heads)
        x = x + g_msa * rms(a, sd[pre + "attention_norm2.weight"], 1e-5)                   # :229
        f = ffn(sd, pre, rms(x, sd[pre + "ffn_norm1.weight"], 1e-5) * s_mlp)
        x = x + g_mlp * rms(f, sd[pre + "ffn_norm2.weight"], 1e-5)                         # :232
    else:
        a = attention(sd, pre, rms(x, sd[pre + "attention_norm1.weight"], 1e-5), mask, freqs, heads)
        x = x + rms(a, sd[pre + "attention_norm2.weight"], 1e-5)                           # :236
        f = ffn(sd, pre, rms(x, sd[pre + "ffn_norm1.weight"], 1e-5))
        x = x + rms(f, sd[pre + "ffn_norm2.weight"], 1e-5)                                 # :239
    return x


def timestep_embed(sd, t, dim=ADALN_EMBED_DIM):
    # transformer.py:54-72 TimestepEmbedder (timestep_embedding, then mlp Linear-SiLU-Linear)
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    h = F.linear(emb, sd["t_embedder.mlp.0.weight"], sd["t_embedder.mlp.0.bias"])
    h = F.silu(h)
    return F.linear(h, sd["t_embedder.mlp.2.weight"], sd["t_embedder.mlp.2.bias"])


def dit_forward(sd, cfg, x, t, cap, cap2, patch=2, fpatch=1):
    """x: [C, 1, H, W] (one sample). cap: [Lc, cap_feat_dim]. cap2: [L, dim] (directvlm stream)."""
    heads, dim = cfg["n_heads"], cfg["dim"]
    C, Fr, H, W = x.shape
    assert patch == 2 and fpatch == 1 and Fr == 1
    tables = rope_tables(cfg["axes_dims"], cfg["axes_lens"], cfg["rope_theta"])
    adaln = timestep_embed(sd, t * cfg["t_scale"])                       # transformer.py:606-607

    # patchify_and_embed (transformer.py:454-588), one sample
    cap_ori = cap.shape[0] + cap2.shape[0]                               # :493-498
    cap_pad = (-cap_ori) % SEQ_MULTI_OF                                  # :500
    cap_total = cap_ori + cap_pad
    cap_pos = coord_grid((cap_total, 1, 1), (1, 0, 0))                   # :502-506
    cap_pad_mask = torch.zeros(cap_total, dtype=torch.bool)              # :509-518
    cap_pad_mask[cap_ori:] = True

    Ft, Ht, Wt = Fr // fpatch, H // patch, W // patch                   # :535
    img = x.reshape(C, Ft, fpatch, Ht, patch, Wt, patch)                 # :537
    img = img.permute(1, 3, 5, 2, 4, 6, 0).reshape(Ft * Ht * Wt, fpatch * patch * patch * C)  # :539
    img_ori = img.shape[0]
    img_pad = (-img_ori) % SEQ_MULTI_OF                                  # :542
    img_pos = coord_grid((Ft, Ht, Wt), (cap_total + 1, 0, 0))            # :544-548
    img_pos = torch.cat([img_pos, torch.zeros(img_pad, 3, dtype=img_pos.dtype)], dim=0)   # :549-557
    img_pad_mask = torch.zeros(img_ori + img_pad, dtype=torch.bool)      # :560-571
    img_pad_mask[img_ori:] = True
    img = torch.cat([img, img[-1:].repeat(img_pad, 1)], dim=0)           # :573-577

    # embed and zero pads (transformer.py:625-633, zero_masked branch)
    xe = F.linear(img, sd["all_x_embedder.2-1.weight"], sd["all_x_embedder.2-1.bias"])
    xe = xe.clone()
    xe[img_pad_mask] = 0.0
    x_freqs = rope(img_pos, tables)
    x_mask = torch.ones(1, img_ori + img_pad, dtype=torch.bool)
    x_mask[0, img_pad_mask] = False                                       # mask_out_alignment_padding (:645-646)
    for i in range(cfg["n_refiner_layers"]):
        xe = block(sd, f"noise_refiner.{i}.", xe[None], x_mask, x_freqs[None], adaln, heads, True)[0]

    # caption: cap_embedder on the 256-row stream, cap2 appended, pads zeroed (transformer.py:656-695)
    ce = F.linear(rms(cap, sd["cap_embedder.0.weight"], cfg["norm_eps"]),
                  sd["cap_embedder.1.weight"], sd["cap_embedder.1.bias"])
    cc = torch.cat([ce, cap2, torch.zeros(cap_pad, cap2.shape[1], dtype=cap2.dtype)], dim=0)
    cc = cc.clone()
    cc[cap_pad_mask] = 0.0
    c_freqs = rope(cap_pos, tables)
    c_mask = torch.ones(1, cap_total, dtype=torch.bool)
    c_mask[0, cap_pad_mask] = False
    for i in range(cfg["n_refiner_layers"]):
        cc = block(sd, f"context_refiner.{i}.", cc[None], c_mask, c_freqs[None], None, heads, False)[0]

    # unified: [image, caption] (transformer.py:705-735)
    uni = torch.cat([xe, cc], dim=0)[None]
    uni_freqs = torch.cat([x_freqs, c_freqs], dim=0)[None]
    uni_mask = torch.ones(1, uni.shape[1], dtype=torch.bool)
    uni_mask[0, : img_ori + img_pad][img_pad_mask] = False
    uni_mask[0, img_ori + img_pad :][cap_pad_mask] = False
    for i in range(cfg["n_layers"]):
        uni = block(sd, f"layers.{i}.", uni, uni_mask, uni_freqs, adaln, heads, True)

    # FinalLayer (transformer.py:244-259), then unpatchify (:426-443)
    scale = 1.0 + F.linear(F.silu(adaln), sd["all_final_layer.2-1.adaLN_modulation.1.weight"],
                           sd["all_final_layer.2-1.adaLN_modulation.1.bias"])
    y = F.layer_norm(uni, (dim,), eps=1e-6) * scale.unsqueeze(1)
    y = F.linear(y, sd["all_final_layer.2-1.linear.weight"], sd["all_final_layer.2-1.linear.bias"])
    y = y[0][:img_ori]                                                   # ori_len tokens
    out = y.reshape(Ft, Ht, Wt, fpatch, patch, patch, C).permute(6, 0, 3, 1, 4, 2, 5).reshape(C, Fr, H, W)
    return out[:, :1]                                                    # multi_frame_output false
