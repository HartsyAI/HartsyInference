"""Released-weight rollout of MovieRoll's own distilled pipeline at 0b5f73e, for the engine's real-weight sampler parity test.

Runs `MovieRollDMDPipeline.execute(RollingMode.SAMPLING)` unchanged on the released distilled T2V DiT, with three substitutions that are stated, not hidden:
  1. FlashAttention-3 (Hopper only) is replaced by torch SDPA (`fa_shim/`, queries taken in chunks so the scores never exceed 512 MiB). The rest of the model code is MovieRoll's.
  2. The text encoders are not run: `encode_text_condition` returns seeded features of the real shapes (Qwen 3584-wide, ByT5 1472-wide) which are saved
     with the output, so the engine is fed the same features. The text-encoder gap is measured separately.
  3. The DiT's 54 blocks are not all resident: each block is built on the meta device and filled from the released file just before its forward and
     dropped after it (a forward pre-hook and a forward hook), so an 8.3B F32 DiT runs on a 12 GB card. The weights are the file's, F32, unchanged.
Everything the sampler draws (`torch.randn` with a generator: the chunk noise and the context noise) is recorded in call order, and every transformer
forward's input window, timesteps and velocity are recorded, so the engine replays the same draws and a failure can be placed at a forward.

TF32 is off. The KV cache is stored in F32 (`--kv-dtype float32`, the engine's own storage; MovieRoll's default is bf16, so a bf16 run is a separate row).

  PYTHONPATH="<fa_shim>;<MovieRoll 0b5f73e>" python dump_movieroll_real_rollout.py --dit <model.safetensors> --height 272 --width 480 --frames 17 \
      --seed 7 --out <dir>
"""
import argparse
import json
import os
import sys
import time
import types

import torch
from safetensors.torch import save_file

QWEN_DIM, BYT5_DIM = 3584, 1472


class FileReader:
    """The released safetensors file read tensor by tensor with positional reads. `safetensors.safe_open` maps the whole 33 GB file copy-on-write, which
    Windows charges against the commit limit; a read per tensor does not, and the OS file cache keeps what fits."""

    _DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}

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
        return torch.frombuffer(data, dtype=self._DTYPES[entry["dtype"]]).reshape(entry["shape"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dit", required=True)
    parser.add_argument("--height", type=int, default=272)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--qwen-tokens", type=int, default=96)
    parser.add_argument("--byt5-tokens", type=int, default=64)
    parser.add_argument("--kv-dtype", default="float32")
    parser.add_argument("--recompute", type=int, default=1, help="1 enables KV recompute at the released threshold (18 chunks); 0 disables it")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--floor-from", default=None,
                        help="precision floor: replay the forwards recorded in this rollout.safetensors on the DiT in bf16 with TF32 and bf16 autocast "
                             "(as MovieRoll ships), block by block from the file, and print each velocity's relative RMS against the recorded F32 one")
    parser.add_argument("--floor-forwards", type=int, default=2, help="how many recorded forwards --floor-from replays")
    parser.add_argument("--shipped-offload", action="store_true",
                        help="the full rollout in the precision MovieRoll ships (bf16 weights, TF32, bf16 autocast) with the blocks loaded around their forward, "
                             "recording as the F32 run does: the precision floor of the rollout (latents bf16 against latents F32, same seed)")
    parser.add_argument("--speed", action="store_true",
                        help="timing run as MovieRoll ships it on one card: the whole DiT resident in bf16, TF32 on, bf16 autocast, nothing recorded; "
                             "needs a card that holds 16.6 GB of weights plus activations. Writes rollout.json and latents.safetensors")
    parser.add_argument("--text-features", default=None,
                        help="safetensors with the engine's real text features (`qwen` [1, tokens, 3584] and, when the prompt has quoted glyph text, `byt5` [1, tokens, 1472]), "
                             "written by `--set diagnostics.movieRollDumpText=<file>`: used instead of the seeded stand-ins, so the rollout answers the prompt. "
                             "Without `byt5`, the ByT5 input is 256 zero tokens with a zero mask (no glyph text). The text encoders are not run here")
    parser.add_argument("--keep-blocks", type=int, default=0,
                        help="keep the first N blocks on the device after their first load (F32: 0.6 GB each) instead of reloading every block from the file around every forward: "
                             "fewer reads of the 33 GB file per forward; the rest still stream. 0 (the default) reloads every block")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    shipped = bool(args.speed or args.floor_from or args.shipped_offload)
    torch.backends.cuda.matmul.allow_tf32 = shipped
    torch.backends.cudnn.allow_tf32 = shipped
    device = torch.device(args.device)

    from movieroll.commons.constants import MODEL_TYPE
    from movieroll.commons.streaming_config import StreamingConfig
    from movieroll.models.transformers.model_configs import load_model
    from movieroll.pipelines.movieroll_dmd_pipeline import MovieRollDMDPipeline
    from movieroll.pipelines.rolling_dmd_runtime import RollingMode
    from movieroll.schedulers.scheduling_flow_match_streaming import FlowMatchStreamingScheduler

    streaming_config = StreamingConfig(
        max_num_latent_frames=120, chunk_size=4, window_size=5, full_history_block_num=6,
        kv_recompute_enabled=bool(args.recompute), kv_recompute_threshold=18, kv_recompute_recent_k=3,
        kv_cache_save_dtype=torch.bfloat16 if shipped else getattr(torch, args.kv_dtype),
    )
    dtype = torch.bfloat16 if shipped else torch.float32
    with torch.device("meta"):
        model = load_model(MODEL_TYPE, {"device": None, "dtype": dtype, "streaming_config": streaming_config})
    model.eval()

    reader = FileReader(args.dit)
    keys = list(reader.keys())

    def fill(module, prefix, strict_keys):
        module.to_empty(device=device)
        state = {k[len(prefix):]: reader.get_tensor(k).to(device=device, dtype=dtype) for k in strict_keys}
        module.load_state_dict(state, strict=True)

    shared = [k for k in keys if not k.startswith("double_blocks.")]
    # The top-level modules are resident for the whole run; every block is loaded around its own forward.
    for name, module in model.named_children():
        if name == "double_blocks":
            continue
        own = [k for k in shared if k.startswith(name + ".")]
        if own:
            fill(module, name + ".", own)
    leftover = [n for n, _ in model.named_parameters() if not n.startswith("double_blocks.") and getattr(dict(model.named_parameters())[n], "is_meta", False)]
    if leftover:
        raise RuntimeError(f"top-level parameters left on meta: {leftover[:5]}")
    # cond_type_embedding is a top-level parameter-holding module too (an nn.Embedding): it is in `named_children` and filled above.

    loaded = {"blocks": 0}

    kept = {}

    def pre(block_index):
        def hook(module, _args, _kwargs):
            if block_index < args.keep_blocks and kept.get(block_index):
                return
            kept[block_index] = True
            prefix = f"double_blocks.{block_index}."
            own = [k for k in keys if k.startswith(prefix)]
            fill(module, prefix, own)
            loaded["blocks"] += 1
        return hook

    def post(module, _args, _kwargs, _output):
        module.to("meta")

    for index, block in enumerate(model.double_blocks):
        if args.speed:
            fill(block, f"double_blocks.{index}.", [k for k in keys if k.startswith(f"double_blocks.{index}.")])
            continue
        block.register_forward_pre_hook(pre(index), with_kwargs=True)
        if index >= args.keep_blocks:
            block.register_forward_hook(post, with_kwargs=True)

    # The pipeline's constructor reads the glyph prompt format's font and colour tables (Glyph-SDXL-v2 assets); the text path is replaced below, so the
    # formatter is stubbed rather than downloaded.
    import movieroll.pipelines.movieroll_pipeline as movieroll_pipeline
    movieroll_pipeline.MultilingualPromptFormat = lambda *_, **__: None
    if args.floor_from:
        from safetensors.torch import load_file
        recorded = load_file(args.floor_from)
        qwen = recorded["qwen"].to(device)
        byt5 = recorded["byt5"].to(device)
        extra = {"byt5_text_states": byt5, "byt5_text_mask": recorded["byt5_mask"].to(torch.int64).to(device)}
        prompt_mask = recorded["qwen_mask"].to(torch.int64).to(device)
        for i in range(args.floor_forwards):
            window = recorded[f"forward_{i:03d}.window"].to(device)
            t = recorded[f"forward_{i:03d}.t"].to(device)
            expected = recorded[f"forward_{i:03d}.velocity"]
            model.kv_cache_manager.clear_kv_cache()
            started = time.time()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                velocity = model(window, t, qwen, prompt_mask, return_dict=False, extra_kwargs=extra, return_kv=False, timestep_txt=t[:, :1],
                                 cond_chunk_sizes=[], noisy_chunk_sizes=[window.shape[2]], current_frame_index=0, training=False)[0]
            diff = (velocity.float().cpu() - expected)
            print(f"FLOOR forward {i}: window {tuple(window.shape)} bf16-vs-F32 relative RMS {(diff.pow(2).sum() / expected.pow(2).sum()).sqrt().item():.3e} "
                  f"({time.time() - started:.0f}s)", flush=True)
        return
    scheduler = FlowMatchStreamingScheduler(num_train_timesteps=1000, shift=5.0)

    class StubVae(torch.nn.Module):
        """Only the config the pipeline reads at construction; the rollout returns latents and never decodes."""

        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(block_out_channels=[128, 256, 512, 1024, 1024], scaling_factor=1.03682)

    pipeline = MovieRollDMDPipeline(
        vae=StubVae(), text_encoder=None, transformer=model, scheduler=scheduler, precision="bf16" if shipped else "fp32", vae_precision="fp32",
        prompt_format_font_path=None, prompt_format_color_path=None,
        byt5_kwarg={"byt5_max_length": 256, "byt5_model": None, "byt5_tokenizer": None},
        text_len=1000, streaming_config=streaming_config, device=device, is_eval=False,
    )
    pipeline.vae_scale_factor = 16

    text_generator = torch.Generator(device="cpu").manual_seed(args.seed + 1000)
    qwen = torch.randn(1, args.qwen_tokens, QWEN_DIM, generator=text_generator)
    byt5 = torch.randn(1, args.byt5_tokens, BYT5_DIM, generator=text_generator)
    qwen_mask = torch.ones(1, args.qwen_tokens, dtype=torch.int64)
    byt5_mask = torch.ones(1, args.byt5_tokens, dtype=torch.int64)
    if args.text_features:
        from safetensors.torch import load_file as load_text_features
        features = load_text_features(args.text_features)
        qwen = features["qwen"].to(torch.float32).contiguous()
        args.qwen_tokens = qwen.shape[1]
        qwen_mask = torch.ones(1, args.qwen_tokens, dtype=torch.int64)
        if "byt5" in features:
            byt5 = features["byt5"].to(torch.float32).contiguous()
            byt5_mask = torch.ones(1, byt5.shape[1], dtype=torch.int64)
        else:
            byt5 = torch.zeros(1, 256, BYT5_DIM)
            byt5_mask = torch.zeros(1, 256, dtype=torch.int64)
        args.byt5_tokens = byt5.shape[1]
        print(f"text features from {args.text_features}: qwen {tuple(qwen.shape)}, byt5 {tuple(byt5.shape)}, byt5 mask sum {int(byt5_mask.sum())}", flush=True)

    def encode_text_condition(_prompt):
        return (qwen.to(device), qwen_mask.to(device), None,
                {"byt5_text_states": byt5.to(device), "byt5_text_mask": byt5_mask.to(device)})

    pipeline.encode_text_condition = encode_text_condition

    draws = []
    real_randn = torch.randn

    def recording_randn(*size, **kwargs):
        out = real_randn(*size, **kwargs)
        if kwargs.get("generator") is not None:
            draws.append(out.detach().to("cpu", torch.float32).contiguous().clone())
        return out

    if not args.speed:
        torch.randn = recording_randn

    forwards = []
    real_forward = model.forward

    def recording_forward(*a, **kw):
        started = time.time()
        # The KV recompute call passes hidden_states and timestep (None) by keyword; the others pass them positionally.
        latent_model_input = kw["hidden_states"] if "hidden_states" in kw else a[0]
        t_expand = kw["timestep"] if "timestep" in kw else (a[1] if len(a) > 1 else None)
        result = real_forward(*a, **kw)
        # A KV recompute call (kv_recompute) rebuilds the cache from clean chunks: it is recorded with its input, the chunk sizes and the new frame index it returns.
        recompute = bool(kw.get("kv_recompute", False))
        # A KV encode call (return_kv) returns no velocity: it is recorded with its input and the frame index it writes at, so the engine can replay it into its own cache.
        encode = bool(kw.get("return_kv", False))
        velocity = None if recompute or encode or result[0] is None else result[0].detach().to("cpu", torch.float32).clone()
        t_record = t_expand.detach().to("cpu", torch.float32).clone() if t_expand is not None else torch.zeros(1)
        frame = int(result) if recompute else int(kw.get("current_frame_index", 0))
        sizes = [int(v) for v in kw["recompute_chunk_sizes"]] if recompute else None
        forwards.append((latent_model_input.detach().to("cpu", torch.float32).clone(), t_record, velocity, time.time() - started, encode, frame, sizes))
        print(f"forward {len(forwards)}: {'recompute' if recompute else 'encode' if encode else 'denoise'} window {tuple(latent_model_input.shape)} at frame {forwards[-1][5]} {forwards[-1][3]:.1f}s", flush=True)
        return result

    if not args.speed:
        model.forward = recording_forward

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    if args.speed:
        torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        result = pipeline.execute(
            mode=RollingMode.SAMPLING, prompt="reference", event_prompts=["reference"], height=args.height, width=args.width,
            video_length=args.frames, denoising_step_list=[1000, 800, 600, 400, 200], context_noise=0.15, generator=generator,
            multitask_type="t2v", cond_latents=None,
        )
    if args.speed:
        torch.cuda.synchronize()
    torch.randn = real_randn
    wall = time.time() - start
    latents = result.generated_latents.detach().to("cpu", torch.float32).contiguous()
    print(f"rollout {wall:.1f}s, {len(forwards)} forwards, {len(draws)} draws, {loaded['blocks']} block loads, latents {tuple(latents.shape)}", flush=True)

    if args.speed:
        with open(os.path.join(args.out, "rollout.json"), "w") as handle:
            json.dump({"mode": "speed", "frames": args.frames, "height": args.height, "width": args.width, "seed": args.seed, "wall_s": wall,
                       "peak_mib": torch.cuda.max_memory_allocated() // (1 << 20), "torch": torch.__version__, "upstream": "0b5f73e",
                       "text_features": args.text_features or "seeded stand-ins",
                       "note": "bf16 resident DiT, TF32 on, bf16 autocast, SDPA (query-chunked, fa_shim) in place of FlashAttention-3, rollout only (no VAE)"}, handle, indent=1)
        # The clean latents, for decoding with the engine's VAE (the `MovieRollDecodeLatentsTests` fact): small, written after the timing.
        save_file({"latents": latents}, os.path.join(args.out, "latents.safetensors"))
        print("speed rollout", wall, "s")
        return
    tensors = {"latents": latents, "qwen": qwen.contiguous(), "byt5": byt5.contiguous(), "qwen_mask": qwen_mask.to(torch.float32), "byt5_mask": byt5_mask.to(torch.float32)}
    for i, draw in enumerate(draws):
        tensors[f"noise_{i:03d}"] = draw
    for i, (window, t, velocity, _, encode, frame, sizes) in enumerate(forwards):
        tensors[f"forward_{i:03d}.window"] = window.contiguous()
        tensors[f"forward_{i:03d}.t"] = t.contiguous()
        if sizes is not None:
            tensors[f"forward_{i:03d}.recompute"] = torch.tensor([float(v) for v in sizes])   # present only for a KV recompute call: the chunk sizes of its window
            tensors[f"forward_{i:03d}.recompute_frame"] = torch.tensor([float(frame)])   # the frame index the recompute returns: the next window starts there
        elif encode:
            tensors[f"forward_{i:03d}.encode"] = torch.tensor([float(frame)])   # present only for an encode call; its value is the frame index the chunk is written at
        else:
            tensors[f"forward_{i:03d}.velocity"] = velocity.contiguous()
    save_file(tensors, os.path.join(args.out, "rollout.safetensors"))
    with open(os.path.join(args.out, "rollout.json"), "w") as handle:
        json.dump({"frames": args.frames, "height": args.height, "width": args.width, "seed": args.seed, "kv_dtype": args.kv_dtype,
                   "recompute": args.recompute, "draws": len(draws), "forwards": len(forwards), "wall_s": wall,
                   "forward_s": [f[3] for f in forwards], "torch": torch.__version__, "upstream": "0b5f73e"}, handle, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
