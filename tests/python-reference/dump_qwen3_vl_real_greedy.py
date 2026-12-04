"""Greedy reference for a real Qwen3-VL dense checkpoint through transformers' Qwen3VLForConditionalGeneration (CPU, F32), for the
engine's real-weight chat test (Qwen3VlChatModelRealWeightsTests).

    python dump_qwen3_vl_real_greedy.py <meta_dir> <weights> [out_dir]

<meta_dir> holds config.json, tokenizer files, chat_template.json and the two processor configs; <weights> is a directory of shards or one
safetensors file under transformers' keys (model.language_model.*, model.visual.*, lm_head.weight when untied). Needs transformers >= 4.57
(see dump_qwen3_vl_tiny.py for the venv). The image (256x256) and the 4-frame video (128x128, 2 fps) are synthetic and already at sizes the
processors keep, so the engine's bilinear resize and transformers' bicubic one both leave them as they are.
Writes <out_dir>/expected.safetensors (default tests/python-reference/qwen3_vl_4b_reference_tensors, gitignored).
"""
import os
import sys
import time

import numpy as np
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers.modeling_utils import no_init_weights

NEW_TOKENS = 32
CAPTURE = 24
QUESTION = "Describe the picture in one sentence, then say what moves in the video."


def synthetic_image() -> np.ndarray:
    y, x = np.mgrid[0:256, 0:256]
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[..., 2] = (x * 255 // 255).astype(np.uint8)                  # blue ramp left to right
    img[..., 1] = 60
    circle = (x - 96) ** 2 + (y - 128) ** 2 < 48 ** 2
    img[circle] = [230, 30, 30]                                       # red disc
    img[150:220, 160:230] = [250, 230, 40]                            # yellow square
    return img


def synthetic_video() -> np.ndarray:
    frames = np.zeros((4, 128, 128, 3), dtype=np.uint8)
    for t in range(4):
        x0 = 8 + 30 * t
        frames[t, 48:80, x0:x0 + 32] = 255                            # a white square moving right
    return frames


def main() -> None:
    meta, weights = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "qwen3_vl_4b_reference_tensors")
    os.makedirs(out, exist_ok=True)
    torch.set_grad_enabled(False)
    t0 = time.time()
    config = Qwen3VLConfig.from_pretrained(meta)
    config._attn_implementation = "eager"
    with no_init_weights():
        model = Qwen3VLForConditionalGeneration(config)
    files = [os.path.join(weights, f) for f in sorted(os.listdir(weights)) if f.endswith(".safetensors")] if os.path.isdir(weights) else [weights]
    model = model.float().eval()
    params = model.state_dict()
    seen = set()
    # One tensor at a time into the F32 model, so the host holds one F32 copy of the weights rather than two.
    for f in files:
        with safe_open(f, framework="pt") as reader:
            for key in reader.keys():
                if key not in params:
                    raise KeyError(f"unexpected weight {key}")
                params[key].copy_(reader.get_tensor(key).float())
                seen.add(key)
    model.tie_weights()
    missing = [k for k in params if k not in seen and not (config.tie_word_embeddings and k == "lm_head.weight")]
    assert not missing, missing[:5]
    print(f"loaded in {time.time() - t0:.0f}s", file=sys.stderr)

    processor = AutoProcessor.from_pretrained(meta)
    image, video = synthetic_image(), synthetic_video()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "video"}, {"type": "text", "text": QUESTION}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], images=[image], videos=[video], do_sample_frames=False,
                       video_metadata=[{"fps": 2.0, "frames_indices": [0, 1, 2, 3], "total_num_frames": 4}], return_tensors="pt")
    print("prompt", inputs["input_ids"].shape, inputs["image_grid_thw"].tolist(), inputs["video_grid_thw"].tolist(), file=sys.stderr)

    t0 = time.time()
    full = model(**inputs, output_hidden_states=True)
    print(f"prefill {time.time() - t0:.0f}s", file=sys.stderr)
    t0 = time.time()
    gen = model.generate(**inputs, max_new_tokens=NEW_TOKENS, do_sample=False, output_logits=True, return_dict_in_generate=True)
    print(f"generate {time.time() - t0:.0f}s", file=sys.stderr)
    generated = gen.sequences[0, inputs["input_ids"].shape[1]:]
    print("reply:", processor.tokenizer.decode(generated), file=sys.stderr)

    expected = {
        "input_ids": inputs["input_ids"][0].to(torch.int32).contiguous(),
        "image_rgb": torch.from_numpy(image).permute(2, 0, 1).float().div(255).contiguous(),
        "video_rgb": torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).contiguous(),
        "pixel_values": inputs["pixel_values"].float().contiguous(),
        "pixel_values_videos": inputs["pixel_values_videos"].float().contiguous(),
        "last_logits": full.logits[0, -1].contiguous(),
        f"hidden_{CAPTURE}": full.hidden_states[CAPTURE][0].contiguous(),
        "generated": generated.to(torch.int32).contiguous(),
        "step_logits": torch.stack([l[0] for l in gen.logits]).contiguous(),
    }
    save_file(expected, os.path.join(out, "expected.safetensors"),
              metadata={"torch": torch.__version__, "transformers": transformers.__version__, "capture": str(CAPTURE), "prompt": text,
                        "question": QUESTION, "weights": os.path.basename(weights)})


if __name__ == "__main__":
    main()
