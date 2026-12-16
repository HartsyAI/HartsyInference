"""A tiny random ACE Music V1 Flash flow stage and what upstream computes with it, for AceFlashFlowParityTests.

Usage: python -I dump_ace_flash_flow_tiny.py <ACE-Music-V1-Flash checkout> <folder holding loguru.py, or - when loguru is installed> <output dir>
Reference: github.com/ACE-Music/ACE-Music-V1-Flash @ 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (dit.py, dit_model.py, dit_tower.py, dit_sampling.py, dit_noise.py, lm/conditions.py).
CPU, F32 compute over BF16-representable weights. Only the size check of the learned rows is replaced, because it admits the released widths alone. Output goes to
tests/HartsyInference.Audio.Tests/Fixtures/AceFlash (committed; random weights only).
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
if sys.argv[2] != "-":
    sys.path.insert(0, sys.argv[2])
import torch
from safetensors.torch import save_file

from acemusic.backend.pytorch import dit, dit_tower
from acemusic.backend.pytorch.dit_model import FlowText2Music
from acemusic.backend.pytorch.dit_noise import seeded_noise
from acemusic.lm.conditions import Condition, format_condition

HIDDEN, TEXT, MUSIC, FFN = 32, 12, 6, 48
SPEC = dict(hidden_size=HIDDEN, intermediate_size=FFN, num_hidden_layers=24, num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_value_heads=4,
            linear_num_key_heads=4, linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, max_position_embeddings=4096, rms_norm_eps=1e-6,
            rope_parameters=dict(type="default", rope_theta=10000000.0, partial_rotary_factor=0.25))
generator = torch.Generator().manual_seed(5)
rand = lambda *shape, std=0.15: (torch.randn(shape, generator=generator) * std).to(torch.bfloat16).float()

state = {}
for i in range(24):
    p = f"layers.{i}."
    state[p + "input_layernorm.weight"] = rand(HIDDEN)
    state[p + "post_attention_layernorm.weight"] = rand(HIDDEN)
    state.update({p + "mlp.gate_proj.weight": rand(FFN, HIDDEN), p + "mlp.up_proj.weight": rand(FFN, HIDDEN), p + "mlp.down_proj.weight": rand(HIDDEN, FFN)})
    if i % 4 == 3:
        a = p + "self_attn."
        state.update({a + "q_proj.weight": rand(64, HIDDEN), a + "k_proj.weight": rand(16, HIDDEN), a + "v_proj.weight": rand(16, HIDDEN), a + "o_proj.weight": rand(HIDDEN, 32),
                      a + "q_norm.weight": rand(8), a + "k_norm.weight": rand(8)})
    else:
        a = p + "linear_attn."
        state.update({a + "in_proj_qkv.weight": rand(96, HIDDEN), a + "in_proj_z.weight": rand(32, HIDDEN), a + "in_proj_b.weight": rand(4, HIDDEN), a + "in_proj_a.weight": rand(4, HIDDEN),
                      a + "out_proj.weight": rand(HIDDEN, 32), a + "conv1d.weight": rand(96, 1, 4, std=0.5), a + "dt_bias": rand(4) - 2, a + "A_log": rand(4),
                      a + "norm.weight": 1 + rand(8)})
    if i >= 18:
        state.update({p + "refiner_key": rand(16, HIDDEN, std=0.8), p + "refiner_value": rand(16, HIDDEN, std=0.8), p + "refiner_scale": torch.tensor(0.3 + 0.05 * i)})
state = {k: v.to(torch.bfloat16).float() if not k.endswith("refiner_scale") else v for k, v in state.items()}
outer = {"target_proj.weight": rand(HIDDEN, 128), "target_proj.bias": rand(HIDDEN), "src_proj.weight": rand(HIDDEN, 128), "src_proj.bias": rand(HIDDEN),
         "proj_in.weight": rand(HIDDEN, 4 * HIDDEN, 1), "proj_in.bias": rand(HIDDEN), "proj_out.weight": rand(HIDDEN, HIDDEN, 1), "proj_out.bias": rand(HIDDEN),
         "prompt_proj.weight": rand(HIDDEN, TEXT), "prompt_proj.bias": rand(HIDDEN), "lyric_proj.weight": rand(HIDDEN, TEXT), "lyric_proj.bias": rand(HIDDEN),
         "flow_head.weight": rand(128, HIDDEN), "flow_head.bias": rand(128), "t_embed.mlp.0.weight": rand(HIDDEN, 256), "t_embed.mlp.0.bias": rand(HIDDEN),
         "t_embed.mlp.2.weight": rand(HIDDEN, HIDDEN), "t_embed.mlp.2.bias": rand(HIDDEN), "embeddings.mask_embed.weight": rand(2, HIDDEN, std=1.0),
         "embeddings.time_embed.weight": rand(3, HIDDEN, std=1.0), "embeddings.ace_music_token_embed.weight": rand(20, MUSIC, std=1.0),
         "embeddings.ace_music_token_proj.weight": rand(HIDDEN, MUSIC), "vocal_ref_encoder.null_token": rand(1, 1, HIDDEN, std=1.0)}
norm, silence = rand(HIDDEN), torch.randn(1, 5, 128, generator=generator)


def learned_rows(layers, tensors, bidirectional):
    for i in range(18, 24):
        for name in ("refiner_key", "refiner_value", "refiner_scale"):
            layers[i].register_buffer(name, tensors[f"layers.{i}.{name}"])
    return True


dit_tower._load_refiner_buffers = learned_rows
device = torch.device("cpu")
model = FlowText2Music(HIDDEN, TEXT, outer)
model.load_state_dict(outer, strict=True, assign=True)
model.transformer = dit_tower.Tower(SPEC, dict(state), norm, device, bidirectional=True, kernels=dit_tower.load_kernels(device))
model.eval().requires_grad_(False)
runtime = object.__new__(dit.AceMusicFlashDiT)
runtime.device, runtime.model, runtime.forward, runtime.silence, runtime.settings = device, model, model, silence[0], {"shift": 1.0}
runtime.gdn_backend = runtime.conv_backend = "reference"
prompt, lyric = torch.randn(1, 5, TEXT, generator=generator), torch.randn(1, 4, TEXT, generator=generator)
runtime._conditions = lambda request: ((prompt, lyric), {"prompt": False})
out = dict(prompt=prompt, lyric=lyric)
for frames in (12, 9):   # the odd length is padded with one silent frame; both run past the three time marks and the five silence rows
    codes = torch.randint(0, 20, (frames,), generator=generator)
    noise = torch.randn(frames, 128, generator=generator)
    calls = []
    runtime.forward = lambda value, *a, **k: (calls.append(value[:frames].clone()), model(value, *a, **k))[1]
    latents, _ = runtime.generate(codes.tolist(), {}, torch.zeros(0, 128), steps=3, full_context=True, noise=noise)
    out.update({f"codes_{frames}": codes.int(), f"noise_{frames}": noise, f"latents_{frames}": latents, f"second_input_{frames}": calls[1]})
    source = silence[0].repeat(4, 1)[: frames + frames % 2]
    value = torch.cat((noise, source[frames:]))
    padded = torch.cat((codes, codes[-1:].expand(frames % 2)))
    mask = (torch.arange(len(value)) < frames).long()
    out[f"velocity_{frames}"] = model(value, source, mask, padded, torch.tensor([0.7]), prompt, lyric)[:frames]
    wide = copy.deepcopy(model).double()
    exact = wide(value.double(), source.double(), mask, padded, torch.tensor([0.7]), prompt.double(), lyric.double())[:frames]
    print(frames, "frames: upstream F32 against F64, relRMS", float((out[f"velocity_{frames}"] - exact).norm() / exact.norm()))
for seed in (7, 2**40 + 123):
    out[f"seeded_{seed}"] = seeded_noise(6, seed)
# A song of 23 frames in windows of 12 that share 6, 2 of them rendered again; the last window has 11 frames and gets no silent one.
dit.WINDOW_FRAMES, context, redo = 12, 6, 2
codes, song = torch.randint(0, 20, (23,), generator=generator), torch.zeros(0, 128)
runtime.forward = model
while len(song) < len(codes):
    start = max(0, len(song) - context)
    end = min(len(codes), start + dit.WINDOW_FRAMES)
    part, _ = runtime.generate(codes[start:end].tolist(), {}, song[start:], seed=7, steps=3, redo=min(redo, len(song) - start))
    song = torch.cat((song[:start], part))
out.update(codes_windows=codes.int(), latents_windows=song)
target = Path(sys.argv[3])
save_file({k: v.contiguous() for k, v in out.items()}, str(target / "ace_flash_flow_tiny_expected.safetensors"))
weights = {f"model.transformer.{k}": v if k.endswith("refiner_scale") else v.to(torch.bfloat16) for k, v in state.items()}
weights.update({f"model.{k}": v.to(torch.bfloat16) for k, v in outer.items()})
weights.update({"model.final_norm.weight": norm.to(torch.bfloat16), "silence_latents": silence})
save_file({k: v.contiguous() for k, v in weights.items()}, str(target / "ace_flash_flow_tiny.safetensors"))
conditions = []
for plan in (dict(bpm=120, timesignature="4/4 time signature", keyscale="C major", vocal_language="no,en"), dict(timesignature="time signature", bpm=-1), dict(keyscale="None", vocal_language="zh")):
    for lyrics in ("[Intro]\n[Outro]", "[Verse]\nla la\n", ""):
        if plan.get("vocal_language") is None and "la" in lyrics:
            continue   # upstream identifies the language there
        text = format_condition(Condition(caption="A song", lyrics=lyrics, duration_seconds=61.04, **plan))
        conditions.append(dict(plan={k: str(v) for k, v in plan.items()}, lyrics=lyrics, prompt=text[0], lyric=text[1]))
(target / "conditions.json").write_text(json.dumps(conditions, indent=0), encoding="utf-8", newline="\n")
print({k: tuple(v.shape) for k, v in out.items()}, float(out["velocity_12"].std()), float(out["latents_12"].std()))
