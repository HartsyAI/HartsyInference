"""Reference outputs of MovieRoll's two text encoders (upstream 0b5f73e) for the engine's real-weight text-encoder test (`MovieRollTextEncoderRealWeightsTests`).

Qwen2.5-VL-7B: MovieRoll's own `TextEncoder.text2tokens` and `TextEncoder.encode` (video template, `hidden_state_skip_layer=2`, no final norm, attention mask on,
`text_len` 1000, the chat prefix cropped), as `MovieRollStreamingPipeline.encode_prompt` calls them. The encoder object is built without `__init__` (its constructor
would load the checkpoint through `AutoModel.from_pretrained`) and given the fields `utils/load.load_text_encoder` gives it. The model is transformers'
`Qwen2_5_VLTextModel` (the `language_model` that `load_text_encoder` keeps), built on the meta device and filled from the file:
  * The weights are the ComfyUI fp8-scaled repack the engine loads (`qwen_2.5_vl_7b_fp8_scaled.safetensors`): each fp8 E4M3 linear weight times its
    `scale_weight`, `scale_input` unused, the embeddings, norms and biases bf16 as stored. So this compares the encoders on the same weights; it does not
    measure the fp8 repack against the bf16 checkpoint upstream loads (Qwen/Qwen2.5-VL-7B-Instruct, about 16 GB, not on the test PC).
  * The embeddings and the final norm are resident; each decoder layer is filled from the file just before its forward and dropped after it, so an
    F32 forward fits a 23 GB container.
  * `--dtype float32` (default) is the reference; upstream ships `--text-encoder-precision fp16`, which `--floor-dtype float16` runs as the precision floor.
  * `hidden_states[-3]` is checked against the output of decoder layer 26 (index 25) with a forward hook, so the tap does not depend on the
    transformers version (upstream pins 4.57.1).

Glyph-ByT5: MovieRoll's own `get_byt5_text_tokens` and `_process_single_byt5_prompt` (read from `pipelines/movieroll_pipeline.py` with `ast`, since the module
imports diffusers), with `extract_glyph_texts` and `MultilingualPromptFormat.format_prompt` (no style: no font or colour tables are read). The model is
transformers' T5 encoder (`T5EncoderModel.get_encoder()`, as upstream's `T5ForConditionalGeneration.get_encoder()`) with the byt5-small config and the
ComfyUI fp16 repack (`byt5_small_glyphxl_fp16.safetensors`, 1510 embedding rows) upcast to F32, upstream's precision. The tokenizer is byt5-small's
without the Glyph-SDXL-v2 colour and font tokens; they only match the literal `<color-N>` / `<xx-font-N>` strings, which unstyled glyph text never contains.

  bash .claude/run-outputs/refenv/run.sh -v "<worktree>:/wt" -v "<MovieRoll 0b5f73e>:/src:ro" -v "E:/Models:/models:ro" -- \\
      python -I /wt/tests/python-reference/movieroll_reference/dump_hy15_text_encoders.py \\
      --qwen /models/HartsyInference/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors --qwen-config /models/hf/Qwen2.5-VL-7B-Instruct-meta \\
      --byt5 /models/HartsyInference/text_encoders/byt5_small_glyphxl_fp16.safetensors --byt5-config /models/hf/byt5-small-meta \\
      --out /work/movieroll-text/text_ref.safetensors

Writes `<out>` (tensors) and `<out minus .safetensors>.json` (prompts, crop start, per-prompt valid lengths, floors, timings, versions). Per prompt i:
`qwen_ids_i` (the valid chat-template ids), `qwen_mask_i` (the cropped mask, text_len long), `qwen_i` [1, valid, 3584] F32 (the masked rows are dropped:
the DiT never attends them), `byt5_ids_i` / `byt5_mask_i` (byt5_max_length long) and `byt5_i` [1, 256, 1472] F32 (zeros under a zero mask when the prompt
quotes nothing, as upstream), and with a floor `qwen_floor_i`.
"""
import argparse
import ast
import importlib.util
import json
import os
import sys
import time

import torch
from safetensors.torch import save_file

PROMPTS = [
    "a red ball bouncing on a wooden table",
    "A slow cinematic tracking shot through a rain-soaked night market in an old harbour town. Paper lanterns in red, amber and teal sway above "
    "narrow stalls selling grilled fish, steamed buns and bright paper umbrellas, and their light ripples across the wet cobblestones. An elderly "
    "vendor in a faded blue apron fans the coals of a small grill while steam curls upward, and a young girl in a yellow raincoat runs past holding "
    "a paper boat, splashing through a shallow puddle. In the background the masts of fishing boats rock gently against a dark sky streaked with "
    "light rain, a neon sign flickers above a noodle shop, and the camera glides forward at walking pace, keeping the girl in the left third of the "
    "frame as shoppers with umbrellas part around her. Shallow depth of field, warm practical light, soft reflections, 35mm film grain.",
    'a cat holds a sign that says "HELLO WORLD" at noon',
    'two signs: "OPEN" and “CLOSED” on a door',
    "",
    'a banner reads "' + "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG " * 7 + '" above the gate',
]

QWEN_TAP_LAYER = 25  # hidden_states[-3] of 28 layers: the output of the 26th decoder layer


class FileReader:
    """A safetensors file read tensor by tensor with positional reads (no whole-file mapping)."""

    _DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn}

    def __init__(self, path):
        self._file = open(path, "rb", buffering=0)
        length = int.from_bytes(self._file.read(8), "little")
        self._header = json.loads(self._file.read(length))
        self._base = 8 + length
        self._header.pop("__metadata__", None)

    def keys(self):
        return list(self._header.keys())

    def get_tensor(self, key):
        entry = self._header[key]
        start, end = entry["data_offsets"]
        self._file.seek(self._base + start)
        data = bytearray(end - start)
        view = memoryview(data)
        read = 0
        while read < len(data):
            read += self._file.readinto(view[read:])
        return torch.frombuffer(data, dtype=self._DTYPES[entry["dtype"]]).reshape(entry["shape"]) if data else torch.empty(entry["shape"])


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def comfy_state(reader, prefix, dtype):
    """The weights under `prefix` with the prefix removed: an fp8 weight times its `scale_weight` (the scale folded in F32, then cast), `scale_input` dropped."""
    state = {}
    for key in reader.keys():
        if not key.startswith(prefix) or key.endswith(".scale_weight") or key.endswith(".scale_input"):
            continue
        tensor = reader.get_tensor(key)
        if tensor.dtype == torch.float8_e4m3fn:
            scale = reader.get_tensor(key[: -len("weight")] + "scale_weight").to(torch.float32)
            tensor = tensor.to(torch.float32) * scale
        state[key[len(prefix):]] = tensor.to(dtype)
    return state


def build_qwen(args, dtype, reader):
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

    config = AutoConfig.from_pretrained(args.qwen_config).text_config
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen2_5_VLTextModel(config)
    model.eval().requires_grad_(False)
    # The rotary table is a buffer computed at construction: build it again off the meta device.
    model.rotary_emb = type(model.rotary_emb)(config=config)
    for name in ("embed_tokens", "norm"):
        module = getattr(model, name)
        module.to_empty(device="cpu")
        module.load_state_dict(comfy_state(reader, f"model.{name}.", dtype), strict=True)
    leftover = [n for n, p in model.named_parameters() if p.is_meta and not n.startswith("layers.")]
    if leftover:
        raise RuntimeError(f"parameters left on meta: {leftover[:5]}")

    def pre(index):
        def hook(module, _args, _kwargs):
            module.to_empty(device="cpu")
            module.load_state_dict(comfy_state(reader, f"model.layers.{index}.", dtype), strict=True)
        return hook

    def post(module, _args, _kwargs, _output):
        module.to("meta")

    for index, layer in enumerate(model.layers):
        layer.register_forward_pre_hook(pre(index), with_kwargs=True)
        layer.register_forward_hook(post, with_kwargs=True)
    return model


def make_text_encoder(model, tokenizer):
    from movieroll.models.text_encoders import PROMPT_TEMPLATE, TextEncoder

    encoder = object.__new__(TextEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.text_encoder_type = "llm"
    encoder.max_length = 1000
    encoder.model = model
    encoder.tokenizer = tokenizer
    encoder.prompt_template = dict(PROMPT_TEMPLATE["li-dit-encode-image-json"])
    encoder.prompt_template_video = dict(PROMPT_TEMPLATE["li-dit-encode-video-json"])
    encoder.use_template = True
    encoder.use_video_template = True
    # utils/load.load_text_encoder: the values MovieRoll was trained with.
    encoder.hidden_state_skip_layer = 2
    encoder.use_attention_mask = True
    encoder.apply_final_norm = False
    encoder.reproduce = False
    encoder.output_key = "last_hidden_state"
    return encoder


def run_qwen(args, dtype, tokenizer):
    reader = FileReader(args.qwen)
    model = build_qwen(args, dtype, reader)
    encoder = make_text_encoder(model, tokenizer)
    tapped = {}
    model.layers[QWEN_TAP_LAYER].register_forward_hook(lambda _m, _a, out: tapped.__setitem__("out", (out[0] if isinstance(out, tuple) else out).detach().clone()))
    start = time.time()
    with torch.no_grad():
        # MovieRollStreamingPipeline.encode_prompt: the video template, text_len tokens after the crop, the encoder on the run's device.
        batch = encoder.text2tokens(list(PROMPTS), data_type="video", max_length=encoder.max_length)
        output = encoder.encode(batch, data_type="video", device=torch.device("cpu"))
    seconds = time.time() - start
    crop = encoder.prompt_template_video["crop_start"]
    tap_match = torch.equal(tapped["out"][:, crop:], output.hidden_state)
    print(f"qwen {dtype}: {seconds:.1f} s, crop_start {crop}, ids {tuple(batch['input_ids'].shape)}, hidden_state {tuple(output.hidden_state.shape)}, "
          f"hidden_states[-3] == layer {QWEN_TAP_LAYER + 1} output: {tap_match}", flush=True)
    if not tap_match:
        raise RuntimeError("hidden_states[-3] is not the output of the 26th decoder layer in this transformers version")
    return batch, output, crop, seconds


def run_byt5(args):
    from transformers import AutoTokenizer, T5Config, T5EncoderModel

    upstream = "/src/movieroll/pipelines/movieroll_pipeline.py" if os.path.exists("/src") else os.path.join(args.src, "movieroll/pipelines/movieroll_pipeline.py")
    src_root = os.path.dirname(os.path.dirname(os.path.dirname(upstream)))
    glyph = load_module("glyph_text", os.path.join(src_root, "movieroll/models/text_encoders/glyph_text.py"))
    fmt = load_module("format_prompt", os.path.join(src_root, "movieroll/models/text_encoders/byT5/format_prompt.py"))
    tree = ast.parse(open(upstream, encoding="utf-8").read())
    wanted = {"get_byt5_text_tokens", "_process_single_byt5_prompt"}
    defs = [node for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "MovieRollStreamingPipeline"
            for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if {d.name for d in defs} != wanted:
        raise SystemExit("MovieRollStreamingPipeline byT5 methods not found")
    namespace = {"torch": torch, "extract_glyph_texts": glyph.extract_glyph_texts}
    exec(compile(ast.Module(body=defs, type_ignores=[]), upstream, "exec"), namespace)

    config = T5Config.from_pretrained(args.byt5_config)
    reader = FileReader(args.byt5)
    shared = reader.get_tensor("shared.weight")
    config.vocab_size = shared.shape[0]
    model = T5EncoderModel(config).eval().requires_grad_(False)
    state = {k: reader.get_tensor(k).to(torch.float32) for k in reader.keys()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(k != "encoder.embed_tokens.weight" for k in missing):
        raise RuntimeError(f"byt5 keys: missing {missing}, unexpected {unexpected}")
    encoder = model.get_encoder()
    if not torch.equal(encoder.embed_tokens.weight, state["shared.weight"]):
        raise RuntimeError("byt5 encoder embed_tokens is not the shared table")

    formatter = object.__new__(fmt.MultilingualPromptFormat)
    stub = type("Stub", (), {"get_byt5_text_tokens": namespace["get_byt5_text_tokens"],
                             "_process_single_byt5_prompt": namespace["_process_single_byt5_prompt"]})()
    stub.byt5_max_length = 256
    stub.byt5_tokenizer = AutoTokenizer.from_pretrained(args.byt5_config)
    stub.byt5_model = encoder
    stub.prompt_format = formatter
    results = []
    start = time.time()
    with torch.no_grad():
        for prompt in PROMPTS:
            embeddings, mask = stub._process_single_byt5_prompt(prompt, torch.device("cpu"))
            texts = glyph.extract_glyph_texts(prompt)
            formatted = formatter.format_prompt(texts, [{"color": None, "font-family": None} for _ in texts]) if texts else None
            ids = (stub.get_byt5_text_tokens(stub.byt5_tokenizer, stub.byt5_max_length, formatted)[0][0] if formatted
                   else torch.zeros(stub.byt5_max_length, dtype=torch.int64))
            results.append((embeddings.to(torch.float32), mask, ids, formatted))
    print(f"byt5: {time.time() - start:.1f} s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--qwen-config", required=True, help="Qwen/Qwen2.5-VL-7B-Instruct config.json and tokenizer files")
    parser.add_argument("--byt5", required=True)
    parser.add_argument("--byt5-config", required=True, help="google/byt5-small config.json and tokenizer files")
    parser.add_argument("--src", default="/src", help="the MovieRoll checkout at 0b5f73e (also on PYTHONPATH)")
    parser.add_argument("--floor-dtype", default=None, choices=["float16", "bfloat16"],
                        help="also run the Qwen encoder in this precision (upstream ships fp16) and record its relative RMS against the F32 reference")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="only the first N prompts (a dry run)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.src)
    if args.limit:
        del PROMPTS[args.limit:]
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    import transformers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.qwen_config, padding_side="right")
    batch, output, crop, qwen_seconds = run_qwen(args, torch.float32, tokenizer)
    byt5 = run_byt5(args)

    tensors, cases = {}, []
    floor = None
    if args.floor_dtype:
        floor_batch, floor_output, _, floor_seconds = run_qwen(args, getattr(torch, args.floor_dtype), tokenizer)
        assert torch.equal(floor_batch["input_ids"], batch["input_ids"])
        floor = {"dtype": args.floor_dtype, "seconds": round(floor_seconds, 1)}
    for i, prompt in enumerate(PROMPTS):
        mask = output.attention_mask[i]
        valid = int(mask.sum())
        qwen = output.hidden_state[i : i + 1, :valid].to(torch.float32).contiguous()
        ids = batch["input_ids"][i][: crop + valid].to(torch.int64).contiguous()
        tensors[f"qwen_{i}"] = qwen
        tensors[f"qwen_ids_{i}"] = ids
        tensors[f"qwen_mask_{i}"] = mask.to(torch.int64).contiguous()
        embeddings, byt5_mask, byt5_ids, formatted = byt5[i]
        tensors[f"byt5_{i}"] = embeddings.contiguous()
        tensors[f"byt5_mask_{i}"] = byt5_mask[0].to(torch.int64).contiguous()
        tensors[f"byt5_ids_{i}"] = byt5_ids.to(torch.int64).contiguous()
        case = {"prompt": prompt, "qwen_valid": valid, "qwen_ids": int(ids.numel()), "byt5_valid": int(byt5_mask.sum()), "glyph_text": formatted,
                "qwen_rms": float(qwen.pow(2).mean().sqrt())}
        if floor is not None:
            shipped = floor_output.hidden_state[i : i + 1, :valid].to(torch.float32)
            tensors[f"qwen_floor_{i}"] = shipped.contiguous()
            case["floor_relative_rms"] = float((shipped - qwen).pow(2).sum().sqrt() / qwen.pow(2).sum().sqrt())
            case["floor_max_abs"] = float((shipped - qwen).abs().max())
        cases.append(case)
        print(json.dumps(case, ensure_ascii=False)[:400], flush=True)
    save_file(tensors, args.out)
    meta = {
        "source": "Tencent-Hunyuan/MovieRoll@0b5f73e2d7cad86826dcf8fc420991d789d88646",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "qwen_weights": os.path.basename(args.qwen), "byt5_weights": os.path.basename(args.byt5),
        "qwen_dtype": "float32", "byt5_dtype": "float32", "crop_start": crop, "text_len": 1000, "byt5_max_length": 256,
        "qwen_seconds": round(qwen_seconds, 1), "floor": floor, "cases": cases,
    }
    with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
