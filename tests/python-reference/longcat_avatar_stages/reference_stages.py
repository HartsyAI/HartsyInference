"""One step-0 forward of the pinned LongCat avatar DiT (58eb336) on the released 1.6 INT8 weights (blocks 0-1), on the CPU, with every
stage dumped in the dtype it is produced in.

  python reference_stages.py <instrumented reference root> <depth-2 release root> <work dir> <progress log>

The model is the reference's own: load_quantized_dit, load_lora for loraA and loraB, enable_lora_mix(alpha 1, 4 steps), step 0.
The reference root is a scratch copy whose avatar DiT file calls builtins.lc_stage after the inline expressions (instrument.py).

What stands in for the GPU, all of it here:
  flash-attn            torch SDPA computed in F32 and rounded once to the query dtype (torch's CPU BF16 SDPA is 2.4e-3 off that)
  BF16 linear, conv3d   computed in F32 and rounded once to BF16 (the GPU accumulates in F32)
  autocast('cuda', float32)  inside those blocks, F.linear takes its inputs and weights in F32 and returns F32
  block-sparse module   a stub that raises (needs triton; enable_bsa is false in this release)
  torch.compile         identity (not on this path); librosa, scipy, imageio, torchvision, pyloudnorm are empty modules (not used)
Inputs are seeded here and saved as F32 .npy for the engine to read.
"""
import builtins
import importlib.machinery
import json
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

root, release, work, log_path = sys.argv[1:5]
FRAMES, HEIGHT, WIDTH, TEXT, VALID = 5, 46, 80, 512, 64
TIMESTEPS = {"t1000": 1000.0, "t979p98": 979.98}
START = time.time()
torch.set_num_threads(int(os.environ.get("HARTSY_LONGCAT_STAGE_THREADS", "8")))
torch.set_grad_enabled(False)


def note(text):
    line = f"{time.strftime('%H:%M:%S')} reference +{time.time() - START:6.0f}s {text}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


# ---- stand-ins -------------------------------------------------------------------------------------------------------------------
def module(name, **members):
    made = types.ModuleType(name)
    made.__spec__ = importlib.machinery.ModuleSpec(name, None)
    made.__dict__.update(members)
    sys.modules[name] = made
    return made


def attend(q, k, v, scale):  # [B, S, H, D]
    a, b, c = (t.transpose(1, 2) for t in (q, k, v))
    if not FLOOR:
        return F.scaled_dot_product_attention(a.float(), b.float(), c.float(), scale=scale).transpose(1, 2).to(q.dtype)
    # F64, one head at a time to bound memory.
    out = torch.empty(a.shape, dtype=q.dtype)
    for head in range(a.shape[1]):
        part = F.scaled_dot_product_attention(wide(a[:, head:head + 1]), wide(b[:, head:head + 1]), wide(c[:, head:head + 1]), scale=scale)
        out[:, head:head + 1] = part.to(q.dtype)
    return out.transpose(1, 2).contiguous()


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None):
    assert dropout_p == 0.0
    CALLS["self_or_cross"] += 1
    return attend(q, k, v, softmax_scale)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0, softmax_scale=None):
    assert dropout_p == 0.0 and len(cu_seqlens_q) == 2 and int(cu_seqlens_q[1]) == q.shape[0] and int(cu_seqlens_k[1]) == k.shape[0]
    CALLS["varlen"] += 1
    return attend(q[None], k[None], v[None], softmax_scale)[0]


CALLS = {"self_or_cross": 0, "varlen": 0}
module("flash_attn", flash_attn_func=flash_attn_func, flash_attn_varlen_func=flash_attn_varlen_func)
for name in ("librosa", "pyloudnorm", "imageio", "torchvision", "scipy", "scipy.signal", "soundfile"):
    module(name)
sys.modules["scipy"].signal = sys.modules["scipy.signal"]
torch.compile = lambda function=None, **_: function if function is not None else (lambda f: f)


def no_bsa(*_, **__):
    raise RuntimeError("block-sparse attention is off in this release (enable_bsa false)")


module("longcat_video.block_sparse_attention", __path__=[])
module("longcat_video.block_sparse_attention.bsa_interface", flash_attn_bsa_3d=no_bsa)

plain_linear, plain_conv3d = F.linear, F.conv3d


AUTOCAST = {"depth": 0, "linear": 0}
# HARTSY_LONGCAT_STAGE_FLOOR=1 is the rounding-floor lane: the same stand-ins computed in F64 and rounded once. Nothing else changes.
FLOOR = os.environ.get("HARTSY_LONGCAT_STAGE_FLOOR") == "1"
ACCUMULATE = torch.float64 if FLOOR else torch.float32


def wide(value):
    return None if value is None else value.to(ACCUMULATE)


def linear(x, weight, bias=None):
    if AUTOCAST["depth"]:
        # autocast('cuda', float32): a linear takes its inputs and weights in F32 and returns F32.
        AUTOCAST["linear"] += 1
        return plain_linear(wide(x), wide(weight), wide(bias)).float()
    if x.dtype == torch.bfloat16:
        assert weight.dtype == torch.bfloat16, weight.dtype
        return plain_linear(wide(x), wide(weight), wide(bias)).bfloat16()
    return plain_linear(x, weight, bias)


def conv3d(x, weight, bias=None, *args, **kwargs):
    if x.dtype == torch.bfloat16:
        return plain_conv3d(wide(x), wide(weight), wide(bias), *args, **kwargs).bfloat16()
    return plain_conv3d(x, weight, bias, *args, **kwargs)


F.linear, F.conv3d = linear, conv3d


class CudaFloat32Autocast:
    """What autocast('cuda', float32) does to the ops these blocks run. Their only autocast-eligible op is the linear (above): the norms
    there are given F32 by the reference itself, and the rest is elementwise, where type promotion already gives F32."""

    def __enter__(self):
        AUTOCAST["depth"] += 1

    def __exit__(self, *_):
        AUTOCAST["depth"] -= 1


plain_autocast = torch.amp.autocast


def autocast(device_type, dtype=None, **kwargs):
    if device_type == "cuda":
        assert dtype is torch.float32, dtype
        return CudaFloat32Autocast()
    return plain_autocast(device_type, dtype=dtype, **kwargs)


torch.amp.autocast = autocast

# ---- dump ------------------------------------------------------------------------------------------------------------------------
CURRENT = {"dir": None, "block": None, "dtypes": {}}


def stage(name, value, block=True):
    if CURRENT["dir"] is None:
        return
    key = f"block{CURRENT['block']}.{name}" if block else name
    assert key not in CURRENT["dtypes"], f"{key} recorded twice"
    CURRENT["dtypes"][key] = [str(value.dtype).replace("torch.", ""), list(value.shape)]
    np.save(os.path.join(CURRENT["dir"], key + ".npy"), value.detach().float().numpy())


builtins.lc_stage = stage
sys.path.insert(0, root)
note("importing the reference")
from longcat_video.modules.quantization import load_quantized_dit  # noqa: E402

note("load_quantized_dit (two blocks)")
dit = load_quantized_dit(release, subfolder="base_model_int8", cp_split_hw=[1, 1])
assert len(dit.blocks) == 2
for key, name in (("dmd", "loraA"), ("opsd", "loraB")):
    note(f"load_lora {name}")
    dit.load_lora(os.path.join(release, name, "lora.safetensors"), key, multiplier=1.0, lora_network_dim=128, lora_network_alpha=64)
# HARTSY_LONGCAT_STAGE_NO_LORA=1 is the side lane that separates the LoRA branch's arithmetic: the same run with no LoRA enabled.
NO_LORA = os.environ.get("HARTSY_LONGCAT_STAGE_NO_LORA") == "1"
if not NO_LORA:
    dit.enable_lora_mix("dmd", "opsd", 1.0, 4)
    dit.set_lora_mix_step(0)
multipliers = {key: sorted({(float(l.multiplier), bool(l.use_lora)) for l in dit.lora_dict[key].loras}) for key in ("dmd", "opsd")}
lora_dtype = str(dit.lora_dict["dmd"].loras[0].lora_down.weight.dtype)
note(f"dit.dtype {dit.dtype}, LoRA dtype {lora_dtype}, LoRAs enabled: {not NO_LORA}, step-0 (multiplier, on): {multipliers}")


def block_enter(index):
    def hook(_module, _inputs):
        CURRENT["block"] = index

    return hook


def after(name, pick=lambda out: out, block=True):
    return lambda _module, _inputs, output: stage(name, pick(output), block)


dit.x_embedder.register_forward_hook(after("x_embedder", lambda o: o[0], block=False))
dit.t_embedder.register_forward_hook(after("t_embedder", block=False))
dit.y_embedder.register_forward_hook(after("y_embedder_raw", lambda o: o[0, 0], block=False))
dit.audio_proj.register_forward_hook(after("audio_proj", lambda o: o[0], block=False))
for index, block in enumerate(dit.blocks):
    block.register_forward_pre_hook(block_enter(index))
    block.attn.register_forward_hook(after("self_attn", lambda o: o[0][0]))
    block.pre_crs_attn_norm.register_forward_hook(after("cross_norm", lambda o: o[0]))
    block.cross_attn.register_forward_hook(after("cross_attn", lambda o: o[0]))
    block.pre_video_crs_attn_norm.register_forward_hook(after("audio_cross_attn_norm", lambda o: o[0]))
    block.pre_audio_crs_attn_norm.register_forward_hook(after("audio_cross_attn_norm_audio", lambda o: o))
    block.audio_cross_attn.register_forward_hook(after("audio_cross_attn", lambda o: o[1][0]))
    block.ffn.register_forward_hook(after("ffn", lambda o: o[0]))
dit.final_layer.register_forward_hook(after("final_layer", lambda o: o[0], block=False))

# ---- inputs ----------------------------------------------------------------------------------------------------------------------
inputs = os.path.join(work, "inputs")
os.makedirs(inputs, exist_ok=True)
rng = np.random.default_rng(1234)
latent = rng.standard_normal((1, 16, FRAMES, HEIGHT, WIDTH)).astype(np.float32)
text = (0.2 * rng.standard_normal((1, 1, TEXT, 4096))).astype(np.float32)
mask = np.zeros((1, TEXT), dtype=np.float32)
mask[:, :VALID] = 1
audio = rng.standard_normal((1, 1 + 4 * (FRAMES - 1), 5, 5, 1280)).astype(np.float32)
for name, value in (("latent", latent), ("text", text), ("text_mask", mask), ("audio", audio)):
    np.save(os.path.join(inputs, name + ".npy"), value)
with open(os.path.join(inputs, "inputs.json"), "w") as handle:
    json.dump({"seed": 1234, "latent_frames": FRAMES, "latent_height": HEIGHT, "latent_width": WIDTH, "text_tokens": TEXT,
               "valid_text_tokens": VALID, "num_cond_latents": 1, "step_index": 0, "timesteps": TIMESTEPS}, handle, indent=2)
note("inputs written")

for tag, value in TIMESTEPS.items():
    out = os.path.join(work, "reference" + ("-nolora" if NO_LORA else "") + ("-f64" if FLOOR else ""), tag)
    os.makedirs(out, exist_ok=True)
    CURRENT.update(dir=out, block=None, dtypes={})
    # As the pipeline builds it (generate_ai2v): the step's timestep in the DiT's dtype, per frame, zero on the conditioning frame.
    dtype = dit.dtype
    timestep = torch.tensor(value, dtype=torch.float32).expand(1).to(dtype).unsqueeze(-1).repeat(1, FRAMES)
    timestep[:, :1] = 0
    note(f"{tag}: forward, timestep {value} -> {float(timestep[0, 1])} in {dtype}")
    velocity = dit(hidden_states=torch.from_numpy(latent).to(dtype), timestep=timestep,
                   encoder_hidden_states=torch.from_numpy(text).to(dtype),
                   encoder_attention_mask=torch.from_numpy(mask).to(torch.int64), num_cond_latents=1,
                   audio_embs=torch.from_numpy(audio).to(dtype))
    stage("velocity", velocity, block=False)
    with open(os.path.join(out, "stages.json"), "w") as handle:
        json.dump({"dtypes": CURRENT["dtypes"], "timestep_in_model": float(timestep[0, 1])}, handle, indent=1)
    note(f"{tag}: {len(CURRENT['dtypes'])} stages; velocity rms {float(velocity.pow(2).mean().sqrt()):.6f}; "
         f"attention calls {CALLS}; autocast linears {AUTOCAST['linear']}")
note("done")
