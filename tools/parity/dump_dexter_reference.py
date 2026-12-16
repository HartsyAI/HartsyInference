"""Offline Dexter-1 reference dump for HartsyInference parity. Engine code never imports or runs this.

Runs SteelmanLabs' own code, unchanged, on small hand-made inputs, in float32 on CPU:
  * dexter_model.prefix.build_prefix_layout (the prefix layout: token order, segment, row index, three-axis positions,
    patch centres and sizes) and format_timestamp / row_has_timestamp;
  * dexter_model.policy.HeadsOnly (status head, step expert, pointer head) on random weights and random hidden states,
    with its pointer decode, plus StepExpert.decode and ActionCoordinates (gesture rows and the pixel encoding).

Upstream: github.com/SteelmanLabs/dexter-1 @ d0599e341 (src/server/dexter_model/{prefix,policy,episode,config}.py).
policy.py also imports lerobot, draccus and a checkpoint loader that the heads do not use and the reference image does
not carry. This script keeps the unchanged source of every top-level statement of policy.py that comes before
`mean_std_normalization` (the heads, the pointer decode, the step expert, the coordinate encoding) and skips the
imports of those packages; prefix.py gets a stub of the three lerobot string constants it reads. Nothing is installed.

Run in the reference container with no network, the upstream source and this folder mounted read-only:
    docker run --rm --network none -v <dexter-1 repo>:/up:ro -v <out dir>:/out hartsy-ref:cpu \
        python -I /up/dump_dexter_reference.py /up/src/server /out/dexter_reference.json
"""
import ast
import hashlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
import transformers

SERVER = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(SERVER))

stub = types.ModuleType("lerobot.utils.constants")
stub.OBS_STATE = "observation.state"
stub.OBS_LANGUAGE_TOKENS = "observation.language.tokens"
stub.OBS_LANGUAGE_ATTENTION_MASK = "observation.language.attention_mask"
for name in ("lerobot", "lerobot.utils"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["lerobot.utils.constants"] = stub

from dexter_model import episode, prefix  # noqa: E402

SKIPPED_IMPORTS = ("lerobot", "draccus", "safetensors", "transformers.initialization")


def load_heads_source() -> dict:
    source = (SERVER / "dexter_model" / "policy.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    stop = next(n.lineno for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mean_std_normalization")
    kept = []
    for node in tree.body:
        if node.lineno >= stop:
            break
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            if module and module.startswith(SKIPPED_IMPORTS):
                continue
        kept.append(node)
    module = types.ModuleType("dexter_policy_heads")
    sys.modules[module.__name__] = module
    namespace = module.__dict__
    exec(compile(ast.Module(body=kept, type_ignores=[]), "policy.py", "exec"), namespace)
    return namespace


policy = load_heads_source()
Segment = prefix.Segment


def flat(tensor) -> list:
    return tensor.detach().float().flatten().tolist()


def fake_tokenizer(texts: list):
    def tokenize(text, add_special_tokens=False):
        texts.append(text)
        return types.SimpleNamespace(input_ids=[1000 + ord(c) for c in text])

    return tokenize


def layout_case(name, prompt, frame_grid, fovea_grid, box, states_xy, times, config):
    texts: list = []
    count = len(times)
    spec = prefix.LayoutSpec(
        config=config,
        tokenizer=fake_tokenizer(texts),
        timestamp_ids={},
        vision_start_id=100,
        vision_end_id=101,
        head_tokens=4,
    )
    state = torch.zeros(1, count, 5)
    state[0, :, :2] = torch.tensor(states_xy, dtype=torch.float32)
    obs_dt = torch.tensor([times], dtype=torch.float32)
    inputs = prefix.LayoutInputs(
        lang_tokens=torch.tensor([prompt]),
        lang_masks=torch.ones(1, len(prompt), dtype=torch.bool),
        state=state,
        obs_dt=obs_dt,
        frame_grids=[tuple(frame_grid)],
        fovea_grids=[tuple(fovea_grid)],
        fovea_boxes=torch.tensor([box], dtype=torch.float32),
    )
    layout = prefix.build_prefix_layout(spec, inputs)
    unit = prefix.cursor_unit_xy(state)[0]
    return {
        "name": name,
        "prompt": prompt,
        "frame_grid": list(frame_grid),
        "fovea_grid": list(fovea_grid),
        "fovea_box": box,
        "row_times": obs_dt[0].tolist(),
        "cursor_unit_xy": flat(unit),
        "marker_texts": texts,
        "token_ids": layout.token_ids[0].tolist(),
        "segment": layout.segment[0].tolist(),
        "index": layout.index[0].tolist(),
        "positions": layout.positions[0].tolist(),
        "image_positions": flat(layout.image_positions[0]),
        "image_sizes": flat(layout.image_sizes[0]),
        "prompt_length": int(layout.prompt_lengths[0]),
        "length": int(layout.segment.shape[1]),
    }


def make_config(history, chunk=4, offset=2):
    return types.SimpleNamespace(
        n_history_cursor_states=history,
        action_offset=offset,
        chunk_size=chunk,
        enable_pointer_head=True,
        fovea_crop_px=224,
        fovea_render_px=672,
    )


def layout_cases() -> list:
    cases = []
    cases.append(layout_case(
        "tiny", [10, 11], (2, 2), (1, 2), [0.5, 0.0, 0.5, 0.5],
        [[-0.8, -0.8], [0.8, -0.8], [-0.8, 0.8], [0.8, 0.8], [0.0, 0.0], [1.0, -1.0]],
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], make_config(6)))
    rng = np.random.default_rng(3)
    times = np.cumsum(rng.uniform(0.02, 0.09, 14)).astype(np.float32)
    times[0] = 7.25
    times[1:] += 7.25
    cases.append(layout_case(
        "irregular", [5, 6, 7, 8, 9, 12, 13], (5, 8), (3, 3), [0.31, 0.22, 0.2, 0.3],
        rng.uniform(-1, 1, (14, 2)).astype(np.float32).tolist(), times.tolist(), make_config(14)))
    cases.append(layout_case(
        "edges", [3], (4, 3), (2, 2), [0.0, 0.0, 1.0, 1.0],
        [[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [0.0, -1.0], [1.0, 0.0], [0.99, 0.01], [-0.01, 0.5], [0.5, -0.99], [0.3, 0.3]],
        [0.125, 0.25, 0.375, 0.5, 0.625, 0.875, 1.005, 1.125, 2.675], make_config(9, chunk=4, offset=2)))
    cases.append(layout_case(
        "chunk8", [21, 22, 23], (3, 4), (2, 3), [0.6, 0.5, 0.3, 0.25],
        rng.uniform(-1, 1, (18, 2)).astype(np.float32).tolist(),
        (np.arange(18, dtype=np.float32) * np.float32(0.05)).tolist(), make_config(18, chunk=8, offset=3)))
    return cases


def heads_case(layout_json: dict) -> dict:
    hidden_size, attn = 8, 4
    torch.manual_seed(5)
    config = types.SimpleNamespace(
        action_token_count=2,
        status_token_count=2,
        pointer_head_hidden_size=attn,
        head_token_count=4,
        head_token_offset=prefix.head_token_offsets(
            status=True, pointer=True, intent=True, status_count=2, shared_action_count=2),
    )
    heads = policy["HeadsOnly"](config, hidden_size).float().eval()
    with torch.no_grad():
        for parameter in heads.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.5)
    length = layout_json["length"]
    hidden = torch.randn(1, length, hidden_size) * 1.5
    segment = torch.tensor(layout_json["segment"])[None]
    image_mask = (segment == int(Segment.FRAME)) | (segment == int(Segment.FOVEA))
    prompt_mask = torch.zeros(1, length, dtype=torch.bool)
    prompt_mask[0, : layout_json["prompt_length"]] = True
    batch = prefix.PrefixBatch(
        embs=hidden,
        pad_masks=torch.ones(1, length, dtype=torch.bool),
        att_masks=torch.ones(1, length, dtype=torch.bool),
        position_ids=None,
        image_mask=image_mask,
        prompt_mask=prompt_mask,
        image_positions=torch.tensor(layout_json["image_positions"]).reshape(1, length, 2),
        image_sizes=torch.tensor(layout_json["image_sizes"]).reshape(1, length, 2),
        head_tokens=4,
        image_is_crop=segment == int(Segment.FOVEA),
    )
    with torch.no_grad():
        read = heads.predict_heads(hidden, batch)
    patches = image_mask[0].nonzero().flatten().tolist()
    weights = {key: {"shape": list(value.shape), "values": flat(value)} for key, value in heads.state_dict().items()}
    return {
        "hidden_size": hidden_size,
        "attention_size": attn,
        "weights": weights,
        "hidden": flat(hidden),
        "patch_slots": patches,
        "patch_scores": [float(read.pointer.heatmap[0, p]) for p in patches],
        "pointer_xy": flat(read.pointer.xy),
        "status_logits": flat(read.status),
        "status_probabilities": flat(read.status.softmax(-1)),
        "gesture_logits": flat(read.gesture),
    }


def step_cases() -> dict:
    """StepExpert.decode through ActionCoordinates: the pointer and gesture to model-space rows, and back."""
    shipped = {"pixel_mean_xy": (650.0169387569567, 382.25309131441554), "pixel_scale_px": 296.3851072094528}
    coordinates = policy["ActionCoordinates"](**shipped)
    expert = policy["StepExpert"](16)
    cases = []
    gestures = list(policy["StepGesture"])
    for width, height in ((1280, 800), (1920, 1080)):
        for held in (False, True):
            for gesture in gestures:
                for xy in ((0.4354328513145447, 0.5069801211357117), (0.0, 1.0)):
                    logits = torch.zeros(1, len(gestures))
                    logits[0, int(gesture)] = 5.0
                    state = torch.zeros(1, 3, 5)
                    state[0, -1, 2] = 1.0 if held else -1.0
                    rows = expert.decode(
                        torch.tensor([xy]), logits, state, 4, coordinates=coordinates,
                        source_wh=torch.tensor([[float(width), float(height)]]))
                    unit = coordinates.decode(rows, torch.tensor([[float(width), float(height)]]))
                    cases.append({
                        "width": width, "height": height, "left_held": held, "gesture": int(gesture), "pointer_xy": list(xy),
                        "model_rows": flat(rows), "unit_rows": flat(unit)})
    return {"shipped": shipped, "gestures": {g.name: int(g) for g in gestures}, "cases": cases}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    layouts = layout_cases()
    result = {
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "upstream": "SteelmanLabs/dexter-1 @ d0599e341",
            "sha256": {n: sha(SERVER / "dexter_model" / n) for n in ("prefix.py", "policy.py", "episode.py", "config.py")},
        },
        "timestamps": {
            str(value): prefix.format_timestamp(value)
            for value in (0.0, 0.005, 0.015, 0.125, 0.375, 1.005, 2.675, 9.995, 12.5, 100.0049)
        },
        "layouts": layouts,
        "heads": heads_case(layouts[0]),
        "steps": step_cases(),
    }
    OUT.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    print("wrote", OUT, OUT.stat().st_size, "bytes")


main()
