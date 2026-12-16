"""Offline Dexter-1 trunk reference dump for HartsyInference parity. Engine code never imports or runs this.

Runs SteelmanLabs' own code, unchanged, on the real checkpoint in float32 on CPU, for one made-up screen:
  * dexter_model.prefix.Qwen3_5Backbone: the vision tower on the frame (resized to its native grid) and on the zoomed crop, the token
    embeddings, and the language trunk over the whole prefix;
  * dexter_model.prefix.build_prefix_layout / gather_slots / assemble_prefix_batch: the layout and the gathered embeddings;
  * dexter_model.policy.HeadsOnly with the checkpoint's heads: the pointer, status and gesture scores.

Upstream: github.com/SteelmanLabs/dexter-1 @ d0599e341. policy.py imports lerobot and draccus, which the reference image does not carry: this
script keeps the unchanged source of the top-level statements of policy.py that come before `mean_std_normalization` (the heads) and of
`make_att_2d_masks`, and skips the imports of those packages; prefix.py gets a stub of the three lerobot string constants it reads. Nothing
is installed. The screen is a seeded picture, the history seeded cursor rows; both are written to the output so a test can feed the same ones.

Run in the reference container with no network, the checkpoint and the upstream source mounted read-only:
    docker run --rm --network none --memory 10g -v <dexter-1 repo>:/up:ro -v <checkpoint dir>:/ckpt:ro -v <out dir>:/out \
        -v <this folder>:/tools:ro hartsy-ref:cpu python -I /tools/dump_dexter_trunk_reference.py /up/src/server /ckpt /out/dexter_trunk.safetensors
"""
import ast
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file

SERVER, CKPT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(SERVER))
torch.set_grad_enabled(False)

stub = types.ModuleType("lerobot.utils.constants")
stub.OBS_STATE = "observation.state"
stub.OBS_LANGUAGE_TOKENS = "observation.language.tokens"
stub.OBS_LANGUAGE_ATTENTION_MASK = "observation.language.attention_mask"
for name in ("lerobot", "lerobot.utils"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["lerobot.utils.constants"] = stub

from dexter_model import prefix  # noqa: E402

SKIPPED_IMPORTS = ("lerobot", "draccus", "safetensors", "transformers.initialization")


def load_policy_source() -> dict:
    source = (SERVER / "dexter_model" / "policy.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    stop = next(n.lineno for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mean_std_normalization")
    kept = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "make_att_2d_masks":
            kept.append(node)
            continue
        if node.lineno >= stop:
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            if module and module.startswith(SKIPPED_IMPORTS):
                continue
        kept.append(node)
    module = types.ModuleType("dexter_policy_heads")
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=kept, type_ignores=[]), "policy.py", "exec"), module.__dict__)
    return module.__dict__


policy = load_policy_source()
config_json = json.loads((CKPT / "pretrained_model" / "config.json").read_text(encoding="utf-8"))
HISTORY, OFFSET, CHUNK = config_json["n_history_cursor_states"], config_json["action_offset"], config_json["chunk_size"]
FOVEA_CROP, FOVEA_RENDER = config_json["fovea_crop_px"], config_json["fovea_render_px"]
MAX_PIXELS = config_json["max_image_pixels"]
SCREEN_W, SCREEN_H = 1280, 800
PROMPT = "Open the settings menu"

started = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - started:7.1f}s] {message}", flush=True)


# The checkpoint, float32 as shipped.
checkpoint = {}
with safe_open(str(CKPT / "pretrained_model" / "model.safetensors"), framework="pt", device="cpu") as handle:
    for key in handle.keys():
        checkpoint[key] = handle.get_tensor(key)
weights_sha = hashlib.sha256((CKPT / "pretrained_model" / "model.safetensors").read_bytes()).hexdigest()
log(f"checkpoint {len(checkpoint)} tensors")

backbone = prefix.Qwen3_5Backbone(str(CKPT / "processor"), MAX_PIXELS)
backbone.vlm.float()
vlm_prefix = "model.vlm_with_expert.vlm."
state = {key[len(vlm_prefix):]: value for key, value in checkpoint.items() if key.startswith(vlm_prefix)}
missing, unexpected = backbone.vlm.load_state_dict(state, strict=False)
assert not unexpected, unexpected[:5]
assert not [m for m in missing if "mtp" not in m], missing[:5]
backbone.vlm.eval()
log("backbone loaded")

hidden_size = backbone.vlm_hidden_size
state_proj = torch.nn.Linear(5, hidden_size)
state_proj.weight.copy_(checkpoint["model.state_proj.weight"])
state_proj.bias.copy_(checkpoint["model.state_proj.bias"])

head_count = 4
head_config = types.SimpleNamespace(
    action_token_count=config_json["shared_action_token_count"],
    status_token_count=config_json["status_token_count"],
    pointer_head_hidden_size=config_json["pointer_head_hidden_size"],
    head_token_count=head_count,
    head_token_offset=prefix.head_token_offsets(
        status=True, pointer=True, intent=True, status_count=config_json["status_token_count"],
        shared_action_count=config_json["shared_action_token_count"]),
)
heads = policy["HeadsOnly"](head_config, hidden_size).float().eval()
head_state = {key[len("model."):]: value for key, value in checkpoint.items()
              if key.startswith(("model.pointer_head.", "model.task_status_head.", "model.step_expert.", "model.head_tokens."))}
heads.load_state_dict(head_state, strict=True)

# The made-up screen: a seeded picture with edges, blocks and noise; the history is a seeded cursor path.
rng = np.random.default_rng(11)
yy, xx = np.mgrid[0:SCREEN_H, 0:SCREEN_W].astype(np.float32)
frame = np.stack([
    0.5 + 0.4 * np.sin(xx / 90.0) * np.cos(yy / 70.0),
    0.5 + 0.4 * np.sin((xx + yy) / 120.0),
    0.5 + 0.4 * np.cos(xx / 40.0 - yy / 55.0),
]).astype(np.float32)
for _ in range(14):
    x0, y0 = int(rng.integers(0, SCREEN_W - 200)), int(rng.integers(0, SCREEN_H - 120))
    frame[:, y0:y0 + int(rng.integers(30, 120)), x0:x0 + int(rng.integers(60, 200))] = rng.uniform(0.05, 0.95, (3, 1, 1)).astype(np.float32)
frame = np.clip(frame + rng.normal(0, 0.02, frame.shape).astype(np.float32), 0.0, 1.0).astype(np.float32)
cursor = np.cumsum(rng.normal(0, 0.03, (HISTORY, 2)), axis=0) + np.array([0.2, -0.1])
cursor = np.clip(cursor, -0.95, 0.95).astype(np.float32)
projection_state = np.zeros((HISTORY, 5), dtype=np.float32)
projection_state[:, :2] = cursor
projection_state[:, 2] = np.where(np.arange(HISTORY) % 17 < 5, 1.0, -1.0)
projection_state[:, 3] = -1.0
row_times = (np.float32(412.5) + np.arange(HISTORY, dtype=np.float32) / np.float32(30.0)).astype(np.float32)
unit = (cursor + 1.0) / 2.0  # cursor_unit_xy of the newest row decides where the crop is cut
crop_x = int(np.clip(unit[-1, 0] * SCREEN_W - FOVEA_CROP / 2, 0, SCREEN_W - FOVEA_CROP))
crop_y = int(np.clip(unit[-1, 1] * SCREEN_H - FOVEA_CROP / 2, 0, SCREEN_H - FOVEA_CROP))
crop = frame[:, crop_y:crop_y + FOVEA_CROP, crop_x:crop_x + FOVEA_CROP].copy()
box = [crop_x / SCREEN_W, crop_y / SCREEN_H, FOVEA_CROP / SCREEN_W, FOVEA_CROP / SCREEN_H]

stats = backbone.pixel_stats
frame_pixels = prefix.prepare_pixels_native(torch.from_numpy(frame)[None], stats, MAX_PIXELS)
crop_pixels = prefix.prepare_pixels_exact(torch.from_numpy(crop)[None], stats, FOVEA_RENDER)
frame_tokens, _, frame_grid_thw = backbone.embed_images_native([frame_pixels])
fovea_tokens, _, fovea_grid_thw = backbone.embed_images_native([crop_pixels])
log(f"vision: frame {tuple(frame_tokens.shape)} grid {frame_grid_thw.tolist()}, crop {tuple(fovea_tokens.shape)} grid {fovea_grid_thw.tolist()}")

layout_config = types.SimpleNamespace(
    n_history_cursor_states=HISTORY, action_offset=OFFSET, chunk_size=CHUNK, enable_pointer_head=True,
    fovea_crop_px=FOVEA_CROP, fovea_render_px=FOVEA_RENDER, head_token_count=head_count)
vlm_config = backbone.vlm.config
marker_ids = {}


def recording_tokenizer(text, add_special_tokens=False):
    out = backbone.processor.tokenizer(text, add_special_tokens=add_special_tokens)
    marker_ids[text] = [int(i) for i in out.input_ids]
    return out


spec = prefix.build_layout_spec(layout_config, recording_tokenizer, vlm_config, timestamp_ids={})
prompt_ids = backbone.processor.tokenizer(PROMPT + "\n", add_special_tokens=False).input_ids
inputs = prefix.LayoutInputs(
    lang_tokens=torch.tensor([prompt_ids]),
    lang_masks=torch.ones(1, len(prompt_ids), dtype=torch.bool),
    state=torch.from_numpy(projection_state)[None],
    obs_dt=torch.from_numpy(row_times)[None],
    frame_grids=[(int(frame_grid_thw[0, 1]) // 2, int(frame_grid_thw[0, 2]) // 2)],
    fovea_grids=[(int(fovea_grid_thw[0, 1]) // 2, int(fovea_grid_thw[0, 2]) // 2)],
    fovea_boxes=torch.tensor([box], dtype=torch.float32),
)
layout = prefix.build_prefix_layout(spec, inputs)
length = int(layout.segment.shape[1])
log(f"layout {length} slots")

# fill_prefix, with the tower tokens computed once above.
text = backbone.embed_language_tokens(layout.token_ids)
projected = state_proj(torch.from_numpy(projection_state)[None])
sources = {
    prefix.Segment.TEXT: text,
    prefix.Segment.STATE: projected.to(text.dtype),
    prefix.Segment.FOVEA: fovea_tokens.to(text.dtype),
    prefix.Segment.HEAD: heads.head_tokens.weight.to(text.dtype).expand(1, -1, -1),
    prefix.Segment.FRAME: frame_tokens.to(text.dtype),
}
batch = prefix.assemble_prefix_batch(
    layout, prefix.gather_slots(layout, sources), prefix.count_layout_tokens(layout), prefix.count_head_slots(layout))
hidden = backbone(
    inputs_embeds=batch.embs, position_ids=batch.position_ids,
    attention_mask=policy["make_att_2d_masks"](batch.pad_masks, batch.att_masks))
log(f"trunk {tuple(hidden.shape)}")
read = heads.predict_heads(hidden, batch)
patch_slots = (batch.image_mask[0]).nonzero().flatten()

result = {
    "frame": torch.from_numpy(frame),
    "crop": torch.from_numpy(crop),
    "projection_state": torch.from_numpy(projection_state),
    "row_times": torch.from_numpy(row_times),
    "prompt_ids": torch.tensor(prompt_ids),
    "fovea_box": torch.tensor(box),
    "frame_tokens": frame_tokens[0].contiguous(),
    "fovea_tokens": fovea_tokens[0].contiguous(),
    "token_ids": layout.token_ids[0].contiguous(),
    "segment": layout.segment[0].to(torch.int64).contiguous(),
    "index": layout.index[0].to(torch.int64).contiguous(),
    "positions": layout.positions[0].to(torch.int64).contiguous(),
    "embeddings": batch.embs[0].contiguous(),
    "hidden": hidden[0].contiguous(),
    "pointer_xy": read.pointer.xy.flatten().contiguous(),
    "pointer_scores": read.pointer.heatmap[0, patch_slots].contiguous(),
    "status_logits": read.status.flatten().contiguous(),
    "gesture_logits": read.gesture.flatten().contiguous(),
}
meta = {
    "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "float32",
    "weights_sha256": weights_sha, "screen": [SCREEN_W, SCREEN_H], "prompt": PROMPT, "length": str(length),
    "frame_grid": json.dumps([int(frame_grid_thw[0, 1]) // 2, int(frame_grid_thw[0, 2]) // 2]),
    "fovea_grid": json.dumps([int(fovea_grid_thw[0, 1]) // 2, int(fovea_grid_thw[0, 2]) // 2]),
    "marker_ids": json.dumps(marker_ids),
    "vision_start_id": str(vlm_config.vision_start_token_id), "vision_end_id": str(vlm_config.vision_end_token_id),
}
meta["screen"] = json.dumps(meta["screen"])
save_file(result, str(OUT), metadata=meta)
log(f"wrote {OUT}")
