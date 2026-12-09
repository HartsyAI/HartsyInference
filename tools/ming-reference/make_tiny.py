"""Tiny Ming-Image reference fixtures, generated from the upstream inclusionAI/Ming-Image source.

Usage (host Python 3.12, no installs):
    python -I tools/ming-reference/make_tiny.py --upstream <checkout of inclusionAI/Ming-Image at UPSTREAM_SHA>

The checkout is not vendored. Clone it at UPSTREAM_SHA, pass its path, and the script checks the SHA when the
checkout is a git repository. Upstream modules are imported unmodified. Two library files that the installed
transformers 4.41.0 and diffusers 0.35.1 lack are loaded from pinned upstream library tags, fetched at run time
into the scratch folder (never committed): transformers v4.57.1 modeling_rope_utils.py, and the AutoencoderMixin
class from diffusers v0.36.0 vae.py (extracted verbatim by AST; it holds only enable/disable flag setters).

Outputs:
    tests/HartsyInference.LLM.Tests/Fixtures/Ming/       LLM side (BailingMoeV2, connector, directvlm)
    tests/HartsyInference.Diffusion.Tests/Fixtures/Ming/  diffusion side (DiT, schedule, VAE)
Each directory gets a meta.json with the upstream SHA, the shims with their source tags and sha256, library
versions, and per-fixture reference status ("upstream-executed", or "re-implemented" with line citations).
"""
import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file

UPSTREAM_REPO = "inclusionAI/Ming-Image"
UPSTREAM_SHA = "041945f5c36d20cbf0fc6debc0a810a747e19644"

SHIM_SOURCES = [
    {
        "module": "transformers.modeling_rope_utils",
        "kind": "module-file",
        "repo": "huggingface/transformers",
        "tag": "v4.57.1",
        "path": "src/transformers/modeling_rope_utils.py",
        "why": "upstream modeling_bailing_moe_v2.py imports ROPE_INIT_FUNCTIONS and dynamic_rope_update from it; "
               "installed transformers 4.41.0 lacks the module. RoPE init only.",
    },
    {
        "module": "diffusers.models.autoencoders.vae:AutoencoderMixin",
        "kind": "class-from-file",
        "repo": "huggingface/diffusers",
        "tag": "v0.36.0",
        "path": "src/diffusers/models/autoencoders/vae.py",
        "why": "upstream diffusion/autoencoder_kl_qwenimage.py imports AutoencoderMixin; installed diffusers 0.35.1 "
               "lacks it. The class is verbatim; it only sets use_tiling/use_slicing flags.",
    },
]

LLM_CFG = dict(
    vocab_size=160, hidden_size=64, intermediate_size=128, num_hidden_layers=20,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
    hidden_act="silu", rms_norm_eps=1e-6, rope_theta=600000.0, partial_rotary_factor=0.5,
    rope_scaling={"type": "video_rope", "factor": None}, use_qkv_bias=False, use_bias=False,
    tie_word_embeddings=False, use_sliding_window=False, sliding_window=64,
    attention_dropout=0.0, output_dropout=0.0, embedding_dropout=0.0,
    first_k_dense_replace=1, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
    num_shared_experts=1, n_group=4, topk_group=2, routed_scaling_factor=2.5,
    moe_router_topk_scaling_factor=2.5, norm_topk_prob=True, use_expert_bias=True,
    router_type="MultiRouter", norm_head=False, norm_softmax=False,
    pad_token_id=98, eos_token_id=99, image_patch_token=100, image_start_token=101,
    image_end_token=102, video_patch_token=103, video_start_token=104, video_end_token=105,
    spatial_merge_size=2, initializer_range=0.02,
    _attn_implementation="eager",   # upstream CLI default (README/infer.py); flash_attn is not installed
)
QUERY_ROWS = 256
GRID_QUERY = [1, 2, 512]          # appand_learnable_tokens gen branch, modeling_bailingmm2.py:607-614 (scale 16)
CONNECTOR_CFG = dict(
    vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, max_position_embeddings=512, rope_theta=1000000.0, rms_norm_eps=1e-6,
    hidden_act="silu", tie_word_embeddings=True,
)
DIRECTVLM_LAYERS = (5, 12, 20)     # mlp/config.json selected_hidden_states_layers
DIT_CFG = dict(
    all_patch_size=(2,), all_f_patch_size=(1,), in_channels=16, dim=64, n_layers=2, n_refiner_layers=1,
    n_heads=4, n_kv_heads=4, norm_eps=1e-5, qk_norm=True, cap_feat_dim=48, rope_theta=256.0, t_scale=1000.0,
    axes_dims=[4, 6, 6], axes_lens=[512, 64, 64], alignment_padding_mode="zero_masked", multi_frame_output=False,
)
VAE_CFG = dict(
    base_dim=8, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[],
    temperal_downsample=[False, True, True], dropout=0.0, input_channels=4, latents_mean=None,
    latents_std=None, scaling_factor=8.0064, shift_factor=0.0,
)


def repo_root():
    return Path(__file__).resolve().parents[2]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def check_upstream(path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        sha = out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    if sha != UPSTREAM_SHA:
        sys.exit(f"upstream checkout is at {sha}, expected {UPSTREAM_SHA}")
    return sha


def install_shims(scratch, meta_shims):
    """Load pinned library files only where the installed library lacks them. Records each shim."""
    import transformers
    import diffusers.models.autoencoders.vae as vae_mod

    for src in SHIM_SOURCES:
        if src["kind"] == "module-file":
            try:
                importlib.import_module(src["module"])
                meta_shims.append({**src, "applied": False, "reason": "installed library has the module"})
                continue
            except ImportError:
                pass
            url = f"https://raw.githubusercontent.com/{src['repo']}/{src['tag']}/{src['path']}"
            local = fetch(url, scratch / "shims" / f"{src['tag']}_{Path(src['path']).name}")
            spec = importlib.util.spec_from_file_location(src["module"], local)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[src["module"]] = mod
            spec.loader.exec_module(mod)
            meta_shims.append({**src, "applied": True, "url": url, "sha256": sha256_file(local)})
        elif src["kind"] == "class-from-file":
            if hasattr(vae_mod, "AutoencoderMixin"):
                meta_shims.append({**src, "applied": False, "reason": "installed library has the class"})
                continue
            url = f"https://raw.githubusercontent.com/{src['repo']}/{src['tag']}/{src['path']}"
            local = fetch(url, scratch / "shims" / f"{src['tag']}_{Path(src['path']).name}")
            tree = ast.parse(local.read_text(encoding="utf-8"))
            node = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AutoencoderMixin"][0]
            ns = {}
            exec(compile(ast.Module([node], []), f"AutoencoderMixin@{src['tag']}", "exec"), ns)
            vae_mod.AutoencoderMixin = ns["AutoencoderMixin"]
            meta_shims.append({**src, "applied": True, "url": url, "sha256": sha256_file(local)})
    return transformers, vae_mod


def extract_function(path, name):
    """Compile one top-level function from an upstream file, unmodified, into a namespace."""
    src = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(src)
    node = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name][0]
    ns = {"torch": torch, "math": math, "Optional": __import__("typing").Optional, "List": list}
    exec(compile(ast.Module([node], []), f"{path}:{name}", "exec"), ns)
    return ns[name]


def bf16_(module):
    """Round every parameter and buffer to bf16 in place, so the fixture weights are exact bf16 values."""
    with torch.no_grad():
        for t in list(module.parameters()) + list(module.buffers()):
            if t.is_floating_point():
                t.copy_(t.to(torch.bfloat16).to(t.dtype))
    return module


def bf16_state(module, prefix=""):
    return {prefix + k: v.detach().to(torch.bfloat16).contiguous() for k, v in module.state_dict().items()
            if v.is_floating_point()}


class Fixture:
    def __init__(self, out_dir):
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.entries = {}
        self.tensors = {}

    def npy(self, name, t):
        arr = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
        np.save(self.dir / f"{name}.npy", arr)
        self.entries[name] = {"file": f"{name}.npy", "shape": list(arr.shape), "dtype": str(arr.dtype)}

    def write_weights(self, name, tensors):
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(self.dir / name))
        self.entries[name] = {"file": name, "tensors": len(tensors), "dtype": "bfloat16"}

    def write_meta(self, meta):
        meta = {**meta, "entries": self.entries}
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_llm(up, ap, fx, versions, shims):
    from configuration_bailing_moe_v2 import BailingMoeV2Config
    from modeling_bailing_moe_v2 import BailingMoeV2Model, BailingMoeV2SparseMoeBlock

    torch.manual_seed(0)
    cfg = BailingMoeV2Config(**LLM_CFG)
    model = bf16_(BailingMoeV2Model(cfg)).eval()
    query = (torch.randn(QUERY_ROWS, cfg.hidden_size) * 0.5).to(torch.bfloat16).float()   # bf16-exact learned queries

    # Sequences: prompt (right-padded), then upstream's append_input_ids... inserts the query block.
    prompts = [list(range(10, 22)), list(range(30, 37))]          # 12 and 7 real tokens
    maxp = max(len(p) for p in prompts)
    ids = torch.full((2, maxp), LLM_CFG["pad_token_id"], dtype=torch.long)
    attn = torch.zeros((2, maxp), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, : len(p)] = torch.tensor(p)
        attn[i, : len(p)] = 1
    append = ap["append"]
    ids2, labels, attn2, gen_mask = append(None, ids, attn, [16], 101, 102, 100)

    grid = torch.tensor([GRID_QUERY, GRID_QUERY], dtype=torch.long)
    image_mask = (ids2 == LLM_CFG["image_patch_token"])
    emb, img_mask, _ = model.prompt_wrap_navit(input_ids=ids2.clip(0, LLM_CFG["vocab_size"] - 1),
                                               config=cfg,
                                               query_embeds_image=torch.cat([query] * ids2.shape[0]))  # one block per sample

    records = {}
    handles = []
    for li, layer in enumerate(model.layers):
        mlp = layer.mlp
        if isinstance(mlp, BailingMoeV2SparseMoeBlock):
            def hook(_m, _i, out, li=li):
                logits, topk = out[1]
                records[f"router_topk_{li:02d}"] = topk
                records[f"router_logits_{li:02d}"] = logits
            handles.append(mlp.register_forward_hook(hook))
    with torch.no_grad():
        out = model(input_ids=ids2, attention_mask=attn2, inputs_embeds=emb, image_grid_thw=grid,
                    image_mask=img_mask, use_cache=False, output_hidden_states=True)
    for h in handles:
        h.remove()
    hs = out.hidden_states
    assert len(hs) == LLM_CFG["num_hidden_layers"] + 1, len(hs)

    # Positions as upstream computes them for video_rope (modeling_bailing_moe_v2.py:1658-1667).
    from modeling_bailing_moe_v2 import get_t_scale_rope_index
    pos, _ = get_t_scale_rope_index(cfg, ids2, grid, None, attn2, scale_factor=2.0)

    fx.npy("input_ids", ids2)
    fx.npy("attention_mask", attn2)
    fx.npy("labels", labels)
    fx.npy("gen_mask", gen_mask)
    fx.npy("image_mask", image_mask)
    fx.npy("image_grid_thw", grid)
    fx.npy("positions", pos)
    for k in range(len(hs)):
        fx.npy(f"hidden_{k:02d}", hs[k])
    for k, v in records.items():
        fx.npy(k, v)
    fx.write_weights("model.safetensors", {**bf16_state(model, "model."), "query_tokens": query.to(torch.bfloat16)})
    (fx.dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str) + "\n", encoding="utf-8")
    return {"model": model, "query": query, "hs": hs, "ids": ids2, "attn": attn2, "labels": labels,
            "gen_mask": gen_mask, "cfg": cfg}


def build_connector_and_directvlm(llm, fx_llm, fx_llm_dir_ref, versions, up):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from diffusers.models.normalization import RMSNorm

    torch.manual_seed(1)
    gen = llm["gen_mask"].bool()
    hidden_last = llm["hs"][-1]
    rows = [hidden_last[b][gen[b]] for b in range(hidden_last.shape[0])]   # 256 patch rows per sample
    proj_in = bf16_(nn.Linear(LLM_CFG["hidden_size"], CONNECTOR_CFG["hidden_size"]))
    connector = bf16_(Qwen2ForCausalLM(Qwen2Config(**CONNECTOR_CFG))).eval()
    proj_out = bf16_(nn.Linear(CONNECTOR_CFG["hidden_size"], DIT_CFG["cap_feat_dim"]))
    outs = []
    with torch.no_grad():
        for r in rows:
            # upstream modeling_bailingmm2.py:751-760 (bidirectional connector call, ones 4D mask)
            scale_embeds = proj_in(r.unsqueeze(0))
            seq = scale_embeds.shape[1]
            # upstream passes ones; transformers 4.41 needs the inverted form (0 = attend), same unmasked result
            c = connector(inputs_embeds=scale_embeds, attention_mask=torch.zeros(1, 1, seq, seq),
                          output_hidden_states=True).hidden_states[-1]
            outs.append(proj_out(c)[0])
    # bidirectional check: changing the last query row must change the first output row
    with torch.no_grad():
        r2 = rows[0].clone()
        r2[-1] = r2[-1] + 1.0
        e2 = proj_in(r2.unsqueeze(0))
        c2 = connector(inputs_embeds=e2, attention_mask=torch.zeros(1, 1, QUERY_ROWS, QUERY_ROWS),
                       output_hidden_states=True).hidden_states[-1]
        delta = (proj_out(c2)[0][0] - outs[0][0]).abs().max().item()
    assert delta > 1e-6, "connector is not bidirectional"

    fx_llm.npy("connector_query_hidden", torch.stack(rows))
    fx_llm.npy("connector_out", torch.stack(outs))
    fx_llm.write_weights("connector_proj.safetensors", {
        **bf16_state(proj_in, "proj_in."), **bf16_state(proj_out, "proj_out."),
    })
    (fx_llm.dir / "connector_config.json").write_text(json.dumps(CONNECTOR_CFG, indent=2) + "\n", encoding="utf-8")
    fx_llm.write_weights("connector.safetensors", bf16_state(connector, "connector."))

    # directvlm: upstream labels, then lines 716-734 re-implemented (they are inline in a method).
    proj_dv = bf16_(nn.Sequential(RMSNorm(3 * LLM_CFG["hidden_size"], eps=1e-5),
                                   nn.Linear(3 * LLM_CFG["hidden_size"], DIT_CFG["dim"], bias=True)))
    hs = llm["hs"]
    labels = llm["labels"]
    attn = llm["attn"]
    with torch.no_grad():
        use = torch.lt(labels, 0).int().to(attn.dtype) * attn           # modeling_bailingmm2.py:719
        max_ind = use.cumsum(-1).argmax(-1).max().item() + 1             # :721
        use = use[:, :max_ind]                                           # :723
        dv = torch.cat([hs[k][:, :max_ind, :] * use.unsqueeze(-1) for k in DIRECTVLM_LAYERS], dim=-1)  # :726-729
        dv = proj_dv(dv.detach())                                        # :733-734
    fx_llm.npy("directvlm_labels", labels)
    fx_llm.npy("directvlm_mask", use)
    fx_llm.npy("directvlm_out", dv)
    fx_llm.npy("directvlm_cut_len", torch.tensor([max_ind]))
    fx_llm.write_weights("directvlm.safetensors", bf16_state(proj_dv, "proj_directvlm."))
    return {"connector_out": torch.stack(outs), "directvlm_out": dv, "max_ind": max_ind,
            "connector_lines": "modeling_bailingmm2.py:751-760", "directvlm_lines": "modeling_bailingmm2.py:716-734"}


def build_dit(fx):
    # Upstream DiffusionTransformer constructs the weights; the forward is the re-implemented reference
    # (dit_reference.py), because upstream attention cannot run on the installed diffusers 0.35.1.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dit_reference as ref
    from diffusion.transformer import DiffusionTransformer

    torch.manual_seed(2)
    model = bf16_(DiffusionTransformer(**DIT_CFG)).eval()
    sd = {k: v.detach().float() for k, v in model.state_dict().items()}
    cases = {"L32": 32, "L20": 20}   # 256+32=288 is a multiple of 32; 256+20=276 pads to 288
    t = torch.tensor([0.7])
    fx.npy("dit_t", t)
    for name, L in cases.items():
        g = torch.Generator().manual_seed(100 + L)
        x = torch.randn(DIT_CFG["in_channels"], 1, 8, 12, generator=g).to(torch.bfloat16).float()
        cap = torch.randn(QUERY_ROWS, DIT_CFG["cap_feat_dim"], generator=g).to(torch.bfloat16).float()
        cap2 = torch.randn(L, DIT_CFG["dim"], generator=g).to(torch.bfloat16).float()
        fx.npy(f"dit_{name}_x", x)
        fx.npy(f"dit_{name}_cap_feats", cap)
        fx.npy(f"dit_{name}_cap_feats_2", cap2)
        with torch.no_grad():
            out = ref.dit_forward(sd, DIT_CFG, x, t, cap, cap2)
        assert tuple(out.shape) == (DIT_CFG["in_channels"], 1, 8, 12), tuple(out.shape)
        fx.npy(f"dit_{name}_out", out)
    fx.write_weights("dit.safetensors", bf16_state(model))
    (fx.dir / "dit_config.json").write_text(json.dumps(DIT_CFG, indent=2) + "\n", encoding="utf-8")


def build_schedule(fx, up, scratch):
    from diffusers import FlowMatchEulerDiscreteScheduler

    calculate_shift = extract_function(up / "diffusion" / "pipeline.py", "calculate_shift")
    mus = {}
    for res in (1024, 2048):
        lat = res // VAE_CFG_SCALE          # vae_scale_factor 8 (2**len(temperal_downsample)) for 2-D latents
        latents_shape = (1, 16, lat, lat)
        # pipeline.py:524-538 (branch and calculate_shift arguments)
        image_seq_len = (latents_shape[2] // 2) * (latents_shape[3] // 2)
        if image_seq_len >= 4096:
            max_image_seq_len, max_shift = image_seq_len, 1.35
        else:
            max_image_seq_len, max_shift = 4096, 1.15
        mu = calculate_shift(image_seq_len, 256, max_image_seq_len, 0.5, max_shift)
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=6.0, use_dynamic_shifting=True)
        sched.sigma_min = 0.0   # pipeline.py:538 sets sigma_min = 0.0 before retrieve_timesteps, so the grid ends at t = 0
        sched.set_timesteps(12, device="cpu", mu=mu)
        sigmas = sched.sigmas.detach().cpu().numpy()
        timesteps = sched.timesteps.detach().cpu().numpy()
        fx.npy(f"sigmas_{res}", sigmas)
        fx.npy(f"timesteps_{res}", timesteps)
        fx.npy(f"model_time_{res}", (1000 - timesteps) / 1000)   # pipeline.py:563
        mus[str(res)] = {"image_seq_len": image_seq_len, "mu": float(mu), "max_shift": max_shift,
                         "max_image_seq_len": max_image_seq_len}
    fx.schedule_mu = mus


VAE_CFG_SCALE = 8


def build_vae(fx):
    from diffusion.autoencoder_kl_qwenimage import AutoencoderKLQwenImage

    torch.manual_seed(3)
    # scaling_factor / shift_factor / null latents_mean/std are config-only; the constructor takes the rest
    ctor = {k: v for k, v in VAE_CFG.items() if k not in ("scaling_factor", "shift_factor", "latents_mean", "latents_std")}
    vae = bf16_(AutoencoderKLQwenImage(**ctor)).eval()
    z = torch.randn(1, VAE_CFG["z_dim"], 1, 2, 3).to(torch.bfloat16).float()
    with torch.no_grad():
        out = vae.decode(z, return_dict=True)
    dec = out.sample if hasattr(out, "sample") else out[0]
    fx.npy("vae_latents", z)
    fx.npy("vae_decoded", dec)
    fx.write_weights("vae.safetensors", bf16_state(vae))
    (fx.dir / "vae_config.json").write_text(json.dumps(VAE_CFG, indent=2) + "\n", encoding="utf-8")


ROTARY_CFG = dict(hidden_size=2048, num_attention_heads=16, num_key_value_heads=4, head_dim=128, partial_rotary_factor=0.5,
                  rope_theta=600000.0, rope_scaling={"type": "video_rope", "factor": None}, max_position_embeddings=32768)


def build_rotary(out_dir, up, git_sha, shims):
    """Upstream rotary embedding at head_dim 128 with partial rotary 0.5 and video_rope, probed through upstream's own apply function.

    positions have t, h and w all different. The combined cos and sin per rotary entry are read from upstream's output with unit-vector
    probes: each probe's rotated output gives cos on its diagonal and sin on its partner entry, so no part of the section map is re-coded here.
    """
    import modeling_bailing_moe_v2 as mbm
    from configuration_bailing_moe_v2 import BailingMoeV2Config

    cfg = BailingMoeV2Config(**ROTARY_CFG)
    rot = mbm.BailingMoeV2RotaryEmbedding3D(cfg)
    T = 40
    t = torch.arange(T)
    positions = torch.stack([t, 2 * t + 5, 100 - 3 * t]).view(3, 1, T)   # t, h, w: pairwise different at every token
    cos, sin = rot(torch.zeros(1, T, 128), positions)                     # upstream [3, 1, T, 64]
    # Probe b is the unit vector on rotary entry b, carried by head b, so one apply gives all 64 entries.
    probes = torch.zeros(1, 64, T, 128)
    for b in range(64):
        probes[0, b, :, b] = 1.0
    rotated, _ = mbm.apply_3d_rotary_pos_emb(probes, torch.zeros_like(probes), cos, sin, mrope_section=[8, 12, 12], rope_type="video_rope")
    cos_full = torch.stack([rotated[0, b, :, b] for b in range(64)], dim=-1)                       # [T, 64]
    sin_full = torch.stack([rotated[0, m - 32, :, m] if m >= 32 else -rotated[0, m + 32, :, m] for m in range(64)], dim=-1)

    fx = Fixture(out_dir)
    fx.npy("positions", positions.view(3, T).to(torch.int64))
    fx.npy("cos", cos_full.to(torch.float32))
    fx.npy("sin", sin_full.to(torch.float32))
    versions = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__}
    fx.write_meta({
        "fixture_set": "rotary: BailingMoeV2 video_rope at head_dim 128, partial rotary 0.5",
        "upstream": {"repo": UPSTREAM_REPO, "sha": UPSTREAM_SHA, "checked_against_git": git_sha is not None},
        "shims": shims, "versions": versions,
        "config": ROTARY_CFG,
        "mrope_section": [8, 12, 12],
        "reference_status": {
            "cos, sin": "upstream-executed: BailingMoeV2RotaryEmbedding3D and apply_3d_rotary_pos_emb (video_rope), unmodified; combined per-entry values read through unit-vector probes",
        },
        "notes": ["cos and sin have 64 entries (the rotary width); entries 64-127 of a head are not rotated."],
    })
    print("wrote rotary fixture to", out_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", required=True, help="checkout of inclusionAI/Ming-Image at UPSTREAM_SHA")
    ap.add_argument("--scratch", default=None, help="scratch folder for fetched library shims (not committed)")
    ap.add_argument("--rotary-only", action="store_true", help="write only the rotary fixture (llm-out/rotary)")
    root = repo_root()
    ap.add_argument("--llm-out", default=str(root / "tests/HartsyInference.LLM.Tests/Fixtures/Ming"))
    ap.add_argument("--dit-out", default=str(root / "tests/HartsyInference.Diffusion.Tests/Fixtures/Ming"))
    args = ap.parse_args()

    up = Path(args.upstream).resolve()
    git_sha = check_upstream(up)
    scratch = Path(args.scratch) if args.scratch else Path(tempfile.gettempdir()) / "ming-reference-scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(up))
    shims = []
    transformers_mod, vae_mod = install_shims(scratch, shims)
    if args.rotary_only:
        build_rotary(Path(args.llm_out) / "rotary", up, git_sha, shims)
        return
    import diffusers
    import modeling_bailingmm2 as bmm

    versions = {"python": sys.version.split()[0], "torch": torch.__version__,
                "transformers_installed": transformers_mod.__version__, "diffusers_installed": diffusers.__version__,
                "numpy": np.__version__}
    upstream = {"repo": UPSTREAM_REPO, "sha": UPSTREAM_SHA, "checked_against_git": git_sha is not None}
    append_fn = bmm.BailingMM2NativeForConditionalGeneration.append_input_ids_with_multiscale_learnable_tokens

    fx_llm = Fixture(Path(args.llm_out))
    llm = build_llm(up, {"append": append_fn}, fx_llm, versions, shims)
    dv = build_connector_and_directvlm(llm, fx_llm, None, versions, up)
    fx_llm.write_meta({
        "fixture_set": "LLM side: BailingMoeV2, connector, directvlm",
        "upstream": upstream, "shims": shims, "versions": versions,
        "reference_status": {
            "bailing_tiny (hidden_NN, positions, router_*, labels, gen_mask)": "upstream-executed: BailingMoeV2Model.prompt_wrap_navit and forward, get_t_scale_rope_index and MoE block unmodified",
            "connector": "re-implemented wiring from modeling_bailingmm2.py:751-760 around a Qwen2ForCausalLM from installed transformers 4.41.0 (upstream loads the connector config with AutoModelForCausalLM; pinned transformers is 4.57.1). hidden_states[-1] from this Qwen2 is post-final-norm (RMSNorm applied), as upstream's use of hidden_states[-1] assumes.",
            "directvlm": "re-implemented from modeling_bailingmm2.py:716-734 (inline in get_condition_embeds_for_image_gen); labels from upstream append_input_ids_with_multiscale_learnable_tokens (:512-570); RMSNorm from installed diffusers 0.35.1",
        },
        "tiny_config": LLM_CFG,
        "bailing_inputs": "prompts 12 and 7 real tokens; upstream append inserts [101] + [100]*256 + [102] after the real tokens; grid [1,2,512] per sample",
        "directvlm_cut_len": dv["max_ind"],
        "notes": ["Weights are bf16-rounded before the reference run, so fixture weights and outputs agree exactly."],
    })

    fx_dit = Fixture(Path(args.dit_out))
    build_dit(fx_dit)
    build_schedule(fx_dit, up, scratch)
    build_vae(fx_dit)
    fx_dit.write_meta({
        "fixture_set": "diffusion side: DiT, schedule, VAE decode",
        "upstream": upstream, "shims": shims, "versions": versions,
        "reference_status": {
            "dit_* (outputs)": "re-implemented, not upstream-executed: tools/ming-reference/dit_reference.py follows diffusion/transformer.py line by line (cited in that file); upstream attention cannot run on installed diffusers 0.35.1 (dispatch_attention_fn signature). Weights are the upstream DiffusionTransformer state dict, bf16-rounded.",
            "sigmas_*, timesteps_*, model_time_*": "calculate_shift extracted verbatim from diffusion/pipeline.py:73-83; mu branch per pipeline.py:524-538; sigma_min = 0.0 per pipeline.py:538; FlowMatchEulerDiscreteScheduler from installed diffusers 0.35.1 (pinned 0.36.0 not installed); set_timesteps(12, mu=...) is the num_inference_steps path",
            "vae_*": "upstream-executed: diffusion/autoencoder_kl_qwenimage.py decode, unmodified; latent scaling by scaling_factor is NOT applied in the fixture",
        },
        "dit_config": DIT_CFG, "vae_config": VAE_CFG,
        "schedule_mu": fx_dit.schedule_mu,
    })
    print("wrote", args.llm_out, "and", args.dit_out)


if __name__ == "__main__":
    main()
