"""Tiny random Qwen3-VL (dense) through transformers' own Qwen3VLForConditionalGeneration, for the engine's chat-decoder parity tests.

Writes tests/HartsyInference.LLM.Tests/Fixtures/Qwen3Vl/{config.json, model.safetensors, expected.safetensors}.
Needs transformers >= 4.57 (Qwen3-VL); run with an isolated venv, e.g.
    python -m venv --system-site-packages .venv-qwen3vl && .venv-qwen3vl/Scripts/python -m pip install transformers==4.57.1
    .venv-qwen3vl/Scripts/python tests/python-reference/dump_qwen3_vl_tiny.py
The prompt holds one 16x24 image (6 merged tokens) and a 3-frame 16x16 video (padded to 4 frames: 2 temporal blocks of 4 tokens),
each block led by its vision start/end and the video blocks by two stand-in timestamp tokens. Every parameter is drawn at random
(norms near 1, nonzero biases, untied lm_head) so a missing QK-norm, bias or head shows in the logits.
"""
import json
import os
import sys

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen2VLImageProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

OUT = os.path.join(os.path.dirname(__file__), "..", "HartsyInference.LLM.Tests", "Fixtures", "Qwen3Vl")
IMAGE, VIDEO, VSTART, VEND = 300, 301, 302, 303
CAPTURE = 4          # hidden_states index the session captures (output of decoder layer 3)
NEW_TOKENS = 8


def config() -> Qwen3VLConfig:
    return Qwen3VLConfig(
        text_config=dict(
            vocab_size=320, hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4,
            num_key_value_heads=2, head_dim=32, max_position_embeddings=512, rms_norm_eps=1e-6, rope_theta=10000.0,
            rope_scaling=dict(rope_type="default", mrope_section=[6, 5, 5], mrope_interleaved=True),
            attention_bias=False, tie_word_embeddings=False),
        vision_config=dict(
            depth=4, hidden_size=32, intermediate_size=64, num_heads=2, in_channels=3, patch_size=4, spatial_merge_size=2,
            temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=16, deepstack_visual_indexes=[1, 2, 3],
            hidden_act="gelu_pytorch_tanh"),
        image_token_id=IMAGE, video_token_id=VIDEO, vision_start_token_id=VSTART, vision_end_token_id=VEND,
        tie_word_embeddings=False)


def randomize(model: torch.nn.Module) -> None:
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1 and ("norm" in name and name.endswith("weight")):
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            elif "embed_tokens" in name:
                p.copy_(torch.randn(p.shape, generator=g))
            else:
                fan_in = p.shape[-1] if p.ndim >= 2 else 16
                if p.ndim > 2:
                    fan_in = int(np.prod(p.shape[1:]))
                p.copy_(torch.randn(p.shape, generator=g) / np.sqrt(fan_in))


def main() -> None:
    torch.manual_seed(0)
    os.makedirs(OUT, exist_ok=True)
    cfg = config()
    model = Qwen3VLForConditionalGeneration(cfg).eval().float()
    model.config._attn_implementation = "eager"
    for sub in (model.model.visual, model.model.language_model):
        sub.config._attn_implementation = "eager"
    randomize(model)

    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(16, 24, 3), dtype=np.uint8)          # H, W, C
    frames = rng.integers(0, 256, size=(3, 16, 16, 3), dtype=np.uint8)      # T, H, W, C
    ip = Qwen2VLImageProcessor(do_resize=False, patch_size=4, temporal_patch_size=2, merge_size=2,
                               image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
    img = ip(images=[image], return_tensors="pt")
    vp = Qwen3VLVideoProcessor(do_resize=False, patch_size=4, temporal_patch_size=2, merge_size=2, do_sample_frames=False,
                               image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
    vid = vp(videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)], return_tensors="pt")
    assert img["image_grid_thw"].tolist() == [[1, 4, 6]], img["image_grid_thw"]
    assert vid["video_grid_thw"].tolist() == [[2, 4, 4]], vid["video_grid_thw"]

    ids = [1, 2, 3, VSTART] + [IMAGE] * 6 + [VEND, 4, 5, 7, 8, VSTART] + [VIDEO] * 4 + [VEND, 9, 10, VSTART] + [VIDEO] * 4 + [VEND, 11, 12, 13]
    input_ids = torch.tensor([ids])
    inputs = dict(input_ids=input_ids, pixel_values=img["pixel_values"], image_grid_thw=img["image_grid_thw"],
                  pixel_values_videos=vid["pixel_values_videos"], video_grid_thw=vid["video_grid_thw"])

    with torch.no_grad():
        visual = model.model.visual
        img_embeds, img_ds = visual(img["pixel_values"], grid_thw=img["image_grid_thw"])
        vid_embeds, vid_ds = visual(vid["pixel_values_videos"], grid_thw=vid["video_grid_thw"])
        positions, _ = model.model.get_rope_index(input_ids, img["image_grid_thw"], vid["video_grid_thw"])
        full = model(**inputs, output_hidden_states=True)

        gen = model.generate(**inputs, max_new_tokens=NEW_TOKENS, do_sample=False, eos_token_id=None, pad_token_id=0,
                             output_logits=True, return_dict_in_generate=True)
        sequence = gen.sequences[0]
        generated = sequence[len(ids):]
        step_logits = torch.stack([l[0] for l in gen.logits])                  # [NEW_TOKENS, vocab]
        # The stream the engine's session holds after decoding: the prompt plus every generated token but the last.
        stream = sequence[: len(ids) + NEW_TOKENS - 1].unsqueeze(0)
        recompute = model(input_ids=stream, pixel_values=img["pixel_values"], image_grid_thw=img["image_grid_thw"],
                          pixel_values_videos=vid["pixel_values_videos"], video_grid_thw=vid["video_grid_thw"],
                          output_hidden_states=True)

    expected = {
        "input_ids": input_ids[0].to(torch.int32),
        "positions": positions[:, 0, :].to(torch.int32).contiguous(),
        "image_rgb": torch.from_numpy(image).permute(2, 0, 1).float().div(255).contiguous(),
        "video_rgb": torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255).contiguous(),
        "pixel_values": img["pixel_values"].float().contiguous(),
        "pixel_values_videos": vid["pixel_values_videos"].float().contiguous(),
        "image_embeds": img_embeds.contiguous(),
        "video_embeds": vid_embeds.contiguous(),
        "logits": full.logits[0].contiguous(),
        f"hidden_{CAPTURE}": full.hidden_states[CAPTURE][0].contiguous(),
        "hidden_2": full.hidden_states[2][0].contiguous(),
        "generated": generated.to(torch.int32).contiguous(),
        "step_logits": step_logits.contiguous(),
        f"stream_hidden_{CAPTURE}": recompute.hidden_states[CAPTURE][0].contiguous(),
        "stream_logits": recompute.logits[0].contiguous(),
    }
    for k, t in enumerate(img_ds):
        expected[f"image_deepstack_{k}"] = t.contiguous()
    for k, t in enumerate(vid_ds):
        expected[f"video_deepstack_{k}"] = t.contiguous()
    save_file(expected, os.path.join(OUT, "expected.safetensors"),
              metadata={"torch": torch.__version__, "transformers": transformers.__version__, "capture": str(CAPTURE)})
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(OUT, "model.safetensors"))
    with open(os.path.join(OUT, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    # Bounds that keep the fixture's already-aligned sizes, so the engine's processor does not resize them.
    for name, kind in (("preprocessor_config.json", "image"), ("video_preprocessor_config.json", "video")):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump({"size": {"shortest_edge": 64, "longest_edge": 1 << 20}, "patch_size": 4, "temporal_patch_size": 2,
                       "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                       "processor_class": "Qwen3VLProcessor", f"{kind}_processor_type": "tiny"}, f, indent=2)
    print("seq", len(ids), "generated", generated.tolist(), "torch", torch.__version__, "transformers", transformers.__version__,
          file=sys.stderr)


if __name__ == "__main__":
    main()
