"""The FLUX.2 Klein prompt features at every Qwen3 layer, through diffusers' own encode path, for OvbTextEncoderTapTests to be
scored against (compare_ovb_text_taps.py).

Calls `Flux2KleinPipeline._get_qwen3_prompt_embeds` (the chat template with enable_thinking=False, right padding to 512, the
attention mask; the same call the pipeline makes) with hidden_states_layers = 1..35 instead of the default (9, 18, 27), so the
output is [1, 512, 35 * hidden] in the pipeline's own tap-major layout. Runs on the CPU.

--compute bf16: the model in bf16, as the pipeline runs it.
--compute fp32: the bf16-stored weights upcast to fp32 one decoder layer at a time (exact for a bf16 checkpoint), with fp32
embeddings, norms and activations, so the floor fits in about 20 GB of host RAM for Qwen3-8B.

    python dump_klein_text_taps.py --encoder <text_encoder dir> --tokenizer <tokenizer dir> --prompt-file segment.txt \\
        --compute bf16 --out taps_bf16.safetensors
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline
from safetensors.numpy import save_file
from transformers import AutoTokenizer, Qwen3ForCausalLM


def upcast_per_layer(model: Qwen3ForCausalLM) -> None:
    """fp32 compute with bf16 storage: embeddings and final norm in fp32, each decoder layer upcast for its own forward."""
    model.model.embed_tokens.float()
    model.model.norm.float()
    model.model.rotary_emb.float()
    for layer in model.model.layers:
        layer.register_forward_pre_hook(lambda m, *_: m.float())
        layer.register_forward_hook(lambda m, *_: m.to(torch.bfloat16))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--compute", choices=["bf16", "fp32"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--max-cpu-gib", type=int, default=0, help="cap host RAM with accelerate disk offload")
    p.add_argument("--offload-folder", default=None)
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    extra = {}
    if args.max_cpu_gib:
        # Disk offload (accelerate): at most this much host RAM, layer weights read from the files as each layer runs.
        # With fp32 the weights are upcast once at load and offloaded as fp32 (exact for a bf16 checkpoint).
        extra = {"device_map": "auto", "max_memory": {"cpu": f"{args.max_cpu_gib}GiB"}, "offload_folder": args.offload_folder}
    load_dtype = torch.float32 if args.compute == "fp32" and args.max_cpu_gib else torch.bfloat16
    model = Qwen3ForCausalLM.from_pretrained(args.encoder, torch_dtype=load_dtype, local_files_only=True, **extra).eval()
    if args.compute == "fp32" and not args.max_cpu_gib:
        upcast_per_layer(model)
    layers = tuple(range(1, model.config.num_hidden_layers))
    prompt = Path(args.prompt_file).read_text(encoding="utf-8").rstrip("\n")
    out = {}
    ids = []
    hook = model.register_forward_pre_hook(
        lambda _m, a, k: ids.append(np.asarray(k.get("input_ids", a[0] if a else None).numpy()[0], dtype=np.float32)),
        with_kwargs=True)
    for name, text in (("cond", prompt), ("uncond", "")):
        start = time.perf_counter()
        with torch.no_grad():
            embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(
                text_encoder=model, tokenizer=tokenizer, prompt=text, dtype=torch.float32, device=torch.device("cpu"),
                max_sequence_length=512, hidden_states_layers=layers)
        out[name] = np.ascontiguousarray(embeds[0].float().numpy())
        out[f"{name}_ids"] = ids[-1]
        print(f"{name}: {embeds.shape} in {time.perf_counter() - start:.0f} s", flush=True)
    hook.remove()
    save_file(out, args.out)


if __name__ == "__main__":
    main()
