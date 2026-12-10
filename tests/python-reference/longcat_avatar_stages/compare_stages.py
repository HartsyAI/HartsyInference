"""Per-stage relative RMS of the engine's probe against the reference dump, knob off and on, in forward order.

  python compare_stages.py <work dir> [-nolora]    writes <work dir>/stage-table[-nolora].md and prints it
"""
import json
import os
import sys

import numpy as np

work = sys.argv[1]
SIDE = sys.argv[2] if len(sys.argv) > 2 else ""  # "-nolora" for the pair without the LoRAs
KNOBS = ("off", "on")
BLOCK = [  # (row label, reference stage, engine stage)
    ("attn_in (136)", "attn_in", "attn_in"),
    ("self_attn (143)", "self_attn", "self_attn"),
    ("after_self (152)", "after_self_f32", "after_self"),
    ("after_self, cast (153)", "after_self", "after_self"),
    ("cross_norm (159)", "cross_norm", "cross_norm"),
    ("cross_attn (159, noisy rows)", "cross_attn", "cross_attn"),
    ("after_cross (159)", "after_cross", "after_cross"),
    ("audio_cross_attn_norm, video (170)", "audio_cross_attn_norm", "audio_cross_attn_norm"),
    ("audio_cross_attn_norm, audio side (170, identity)", "audio_cross_attn_norm_audio", "../audio_proj"),
    ("audio_cross_attn (170)", "audio_cross_attn", "audio_cross_attn"),
    ("audio_cross_attn_modulated (174)", "audio_cross_attn_modulated", "audio_cross_attn_modulated"),
    ("after_audio (178)", "after_audio_f32", "after_audio"),
    ("after_audio, cast (179)", "after_audio", "after_audio"),
    ("ffn_in (182)", "ffn_in", "ffn_in"),
    ("ffn (183)", "ffn", "ffn"),
    ("out (185, before the cast)", "out_f32", "out"),
    ("out (186)", "out", "out"),
]
ROWS = [("x_embedder", "x_embedder", "x_embedder"), ("t_embedder", "t_embedder", "t_embedder"),
        ("y_embedder (zero pad applied)", "y_embedder_raw", "y_embedder"), ("audio_proj", "audio_proj", "audio_proj")]
for index in (0, 1):
    for label, reference, engine in BLOCK:
        engine_name = engine[3:] if engine.startswith("../") else f"block{index}.{engine}"
        ROWS.append((f"block{index} {label}", f"block{index}.{reference}", engine_name))
ROWS += [("final_layer", "final_layer", "final_layer"), ("velocity", "velocity", "velocity")]

inputs = json.load(open(os.path.join(work, "inputs", "inputs.json")))
mask = np.load(os.path.join(work, "inputs", "text_mask.npy")).reshape(-1)


def relative(actual, expected):
    actual, expected = actual.astype(np.float64), expected.astype(np.float64)
    return float(np.sqrt(np.mean((actual - expected) ** 2)) / np.sqrt(np.mean(expected ** 2)))


def on_grid(values):
    """Share of F32 values whose low 16 bits are zero, that is, values BF16 can hold."""
    return float(np.mean((values.view(np.uint32) & 0xFFFF) == 0))


def bf16_ordinal(values):
    """The BF16 value of each element of a BF16-exact F32 array as a signed ordinal: neighbouring BF16 values differ by one."""
    bits = (values.view(np.uint32) >> 16).astype(np.int64)
    return np.where(bits & 0x8000, -(bits & 0x7FFF), bits)


def flips(actual, expected):
    """For two BF16-exact arrays: the share of unequal elements, and the share of those that are neighbouring BF16 values."""
    distance = np.abs(bf16_ordinal(actual) - bf16_ordinal(expected))
    unequal = distance > 0
    if not unequal.any():
        return 0.0, 1.0
    return float(unequal.mean()), float((distance[unequal] == 1).mean())


# The rounding floor is measured, not assumed: reference-f64 is the same reference with its stand-in linear, convolution and attention
# computed in F64 and rounded once. A stage is beyond the floor when the engine's error is over 1e-5 and over 3x that lane's.
FLOOR_FACTOR = 3.0

lines = [f"Inputs: seed {inputs['seed']}, latent [1,16,{inputs['latent_frames']},{inputs['latent_height']},{inputs['latent_width']}], "
         f"{inputs['valid_text_tokens']}/{inputs['text_tokens']} text tokens, one conditioning frame, step 0 (loraA at 1, loraB off)."]
summary = {}
for tag, value in inputs["timesteps"].items():
    reference_dir = os.path.join(work, "reference" + SIDE, tag)
    meta = json.load(open(os.path.join(reference_dir, "stages.json")))
    lines += ["", f"### timestep {value} (the reference's model sees {meta['timestep_in_model']})", "",
              "| stage | reference dtype | relRMS, knob off | relRMS, knob on | floor (reference F32 vs F64) | "
              "BF16-exact share: reference / off / on | unequal share (of those, one BF16 step): knob on ; floor |",
              "|---|---|---|---|---|---|---|"]
    first, beyond, grid_disagrees = {}, {}, []
    for label, reference_name, engine_name in ROWS:
        dtype = meta["dtypes"][reference_name][0]
        expected = np.load(os.path.join(reference_dir, reference_name + ".npy"))
        if reference_name == "y_embedder_raw":
            expected = expected * mask[:, None].astype(np.float32)
        errors, grids, flip, floor_flip, floor = {}, {}, "-", "-", None
        share = on_grid(np.ascontiguousarray(expected, dtype=np.float32))
        floor_path = os.path.join(work, "reference" + SIDE + "-f64", tag, reference_name + ".npy")
        if os.path.exists(floor_path):
            wide = np.load(floor_path)
            if reference_name == "y_embedder_raw":
                wide = wide * mask[:, None].astype(np.float32)
            floor = relative(wide, expected)
            if share == 1.0 and on_grid(np.ascontiguousarray(wide, dtype=np.float32)) == 1.0:
                unequal, neighbours = flips(np.ascontiguousarray(wide, dtype=np.float32), np.ascontiguousarray(expected, dtype=np.float32))
                floor_flip = f"{unequal:.2e} ({neighbours:.4f})"
        for knob in KNOBS:
            path = os.path.join(work, "engine-" + knob + SIDE, tag, engine_name + ".npy")
            expected_bytes = None if not os.path.exists(path) else os.path.getsize(path)
            if expected_bytes is None:
                errors[knob], grids[knob] = None, None  # not produced: the engine run did not reach this stage
                continue
            actual = np.load(path)
            target = expected
            if reference_name.endswith(".cross_attn") and actual.size != expected.size:
                skipped = expected.reshape(-1, actual.shape[-1])
                condition = skipped.shape[0] - actual.reshape(-1, actual.shape[-1]).shape[0]
                assert condition > 0 and not skipped[:condition].any(), "the reference's conditioning rows are not zero"
                target = skipped[condition:]
            assert actual.size == target.size, (label, actual.shape, target.shape)
            errors[knob] = relative(actual.reshape(target.shape), target)
            grids[knob] = on_grid(np.ascontiguousarray(actual, dtype=np.float32))
            if errors[knob] > 1e-5 and knob not in first:
                first[knob] = (label, errors[knob])
            if knob == "on" and share == 1.0 and grids[knob] == 1.0:
                unequal, neighbours = flips(np.ascontiguousarray(actual.reshape(target.shape), dtype=np.float32),
                                            np.ascontiguousarray(target, dtype=np.float32))
                flip = f"{unequal:.2e} ({neighbours:.4f})"
            if floor is not None and errors[knob] > max(1e-5, FLOOR_FACTOR * floor) and knob not in beyond:
                beyond[knob] = (label, errors[knob], floor)
        # The F32 rows before a cast are skipped here: the engine's probe records those stages after its rounding.
        if grids["on"] is not None and not reference_name.endswith("_f32") and (share == 1.0) != (grids["on"] == 1.0):
            grid_disagrees.append(f"{label}: reference {share:.3f}, knob on {grids['on']:.3f}")
        show = lambda value, form: "not run" if value is None else format(value, form)
        lines.append(f"| {label} | {dtype} | {show(errors['off'], '.2e')} | {show(errors['on'], '.2e')} | {show(floor, '.2e')} | "
                     f"{share:.3f} / {show(grids['off'], '.3f')} / {show(grids['on'], '.3f')} | {flip} ; {floor_flip} |")
        summary.setdefault(tag, {})[label] = {"dtype": dtype, **errors, "floor": floor, "grid_reference": share,
                                             "grid_off": grids["off"], "grid_on": grids["on"], "flips_on": flip, "flips_floor": floor_flip}
    for knob in KNOBS:
        for found, title in ((first, "First stage over 1e-5"), (beyond, "First stage over 1e-5 and over 3x the rounding floor")):
            detail = ", floor ".join(f"{v:.2e}" for v in found[knob][1:]) if knob in found else ""
            text = f"{found[knob][0]} ({detail})" if knob in found else "none"
            lines.append("")
            lines.append(f"{title}, knob {knob}: {text}.")
    lines += ["", "BF16 grid: stages where the reference is wholly on it and knob on is not, or the reverse: "
              + ("; ".join(grid_disagrees) if grid_disagrees else "none") + "."]
table = "\n".join(lines) + "\n"
open(os.path.join(work, f"stage-table{SIDE}.md"), "w", encoding="utf-8", newline="\n").write(table)
json.dump(summary, open(os.path.join(work, f"stage-table{SIDE}.json"), "w"), indent=1)
print(table)
