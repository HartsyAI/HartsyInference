"""Dumps LongCat's own umT5 prompt states as the reference computes them, for a comparison with the engine's umT5 (the fp8-scaled Comfy side
model): meituan-longcat/LongCat-Video text_encoder (google/umt5-xxl, stored F32) and tokenizer, encoded as the avatar pipeline's
_get_t5_prompt_embeds does at 58eb336 (padding to 512, truncation, special tokens, the attention mask passed to the encoder,
last_hidden_state), with the model loaded in BF16 as the demos load it (torch_dtype=torch.bfloat16), and again in F32 for the floor.

    python dump_umt5.py <LongCat-Video folder> <out dir> [--dtypes bf16,f32] [--threads N]

Writes prompts.json (the prompts, in order), and per prompt i: ids_i.npy (int64 [512]), mask_i.npy (int64 [512]) and states_<dtype>_i.npy
(float32 [512, 4096]). CPU only; the BF16 run uses torch's CPU BF16 matmuls, not a GPU's. The prompts are plain ASCII, so the pipeline's
prompt_clean (ftfy, HTML unescape, whitespace) leaves them as they are; the script checks that whitespace rule.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

PROMPTS = [
    "a person speaking",
    "A young woman with long dark hair talks to the camera in a bright kitchen, smiling, natural light, close-up portrait.",
    "",
    # The avatar demo's negative prompt (run_demo_avatar_single_audio_to_video.py line 77).
    "Close-up, Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst "
    "quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, "
    "disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("out")
    parser.add_argument("--dtypes", default="bf16,f32")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    os.makedirs(args.out, exist_ok=True)
    from transformers import AutoTokenizer, UMT5EncoderModel

    for prompt in PROMPTS:
        assert prompt == " ".join(prompt.split()), "prompt_clean would change this prompt"
    tokenizer = AutoTokenizer.from_pretrained(args.base, subfolder="tokenizer")
    batches = []
    for i, prompt in enumerate(PROMPTS):
        inputs = tokenizer([prompt], padding="max_length", max_length=512, truncation=True, add_special_tokens=True,
                           return_attention_mask=True, return_tensors="pt")
        np.save(os.path.join(args.out, f"ids_{i}.npy"), inputs.input_ids[0].numpy().astype(np.int64))
        np.save(os.path.join(args.out, f"mask_{i}.npy"), inputs.attention_mask[0].numpy().astype(np.int64))
        batches.append(inputs)
    report = {"prompts": PROMPTS, "valid_tokens": [int(b.attention_mask.sum()) for b in batches], "seconds": {}}

    for name in args.dtypes.split(","):
        dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[name]
        started = time.time()
        model = UMT5EncoderModel.from_pretrained(args.base, subfolder="text_encoder", torch_dtype=dtype).eval()
        for i, inputs in enumerate(batches):
            states = model(inputs.input_ids, inputs.attention_mask).last_hidden_state[0]
            np.save(os.path.join(args.out, f"states_{name}_{i}.npy"), states.float().numpy())
            print(f"{name} prompt {i}: {time.time() - started:.0f} s", flush=True)
        report["seconds"][name] = round(time.time() - started, 1)
        del model

    report["torch"] = torch.__version__
    import transformers
    report["transformers"] = transformers.__version__
    with open(os.path.join(args.out, "prompts.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report["seconds"]))


if __name__ == "__main__":
    main()
