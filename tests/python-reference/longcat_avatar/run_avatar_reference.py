"""Runs the pinned single-speaker LongCat-Video-Avatar reference (meituan-longcat/LongCat-Video @ 58eb336, run_demo_avatar_single_audio_to_video.py)
for one image-to-video segment of 1.6 (or 1.5), for a comparison with the engine on the same card: speed, memory, latents and frames.

What it keeps from the demo: the pipeline class and its generate_ai2v, load_quantized_dit (or the BF16 base), loraA and loraB through load_lora
and enable_lora_mix, the Whisper features through the pipeline's get_audio_embedding, the scheduler of the checkpoint, the audio window indices
and the cut to the clip plus one second with zero padding. What differs, and is written into report.json:

- attention is torch SDPA (flash_attn is replaced; block-sparse attention is not used);
- one process, no torch.distributed, no context parallel;
- umT5 encodes the prompt once and is freed, and Whisper is freed after the features, before the DiT is on the card;
- vocal separation is off unless --separate is given (the engine's default is off too; --separate runs the demo's separate_vocals, which needs
  audio-separator and the Kim_Vocal_2 ONNX file);
- the starting noise is drawn here with the demo's generator (seed + 0 on rank 0) and saved, or read from --noise.

    python run_avatar_reference.py --repo <LongCat-Video @58eb336> --checkpoint <LongCat-Video-Avatar-1.6> --base <LongCat-Video> \\
        --whisper <whisper-large-v3> --image portrait.png --audio speech.wav --out <dir> [--dump-steps] [--dump-conditioning]

Defaults are the 1.6 card's distilled command: --model-type avatar-v1.6 --int8 --steps 8 --mix-steps 4 --mix-alpha 1.0 --resolution 480p,
93 frames, guidance 1 (unguided). --self-check runs only the host-side preparation (audio cut, padding, windows) on synthetic data and exits.

Writes: noise.npy (float32 [1, 16, F, H/8, W/8]), final_latent.npy, steps/step_NNN.npy with --dump-steps (the noisy frames after each step),
the engine's step-0 conditioning names with --dump-conditioning (text_embeddings_step00, text_mask_step00, audio_embedding_step00 as the DiT
receives it), frame_NNN.png (lossless, as the demo converts), video.mp4 with the driving audio when ffmpeg is present, and report.json (stage
seconds, per-step seconds, peak GPU bytes per stage, placement, arguments).
"""

import argparse
import gc
import importlib.machinery
import json
import math
import os
import subprocess
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

PROMPT = "a person speaking"
# run_demo_avatar_single_audio_to_video.py line 77.
NEGATIVE_PROMPT = ("Close-up, Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, "
                   "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, "
                   "deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the "
                   "background, walking backwards")
SAMPLE_RATE = 16000


def install_stubs():
    """flash-attn and block-sparse attention, which the reference imports and a runner without them replaces with SDPA."""
    import diffusers.utils  # noqa: F401  (diffusers looks for flash_attn when first imported; it must look before the stub exists)

    def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **_):  # [B, S, H, D]
        assert not causal, "the SDPA stub has no causal mask"
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=softmax_scale)
        return out.transpose(1, 2)

    def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, softmax_scale=None,
                               causal=False, **_):
        assert not causal, "the SDPA stub has no causal mask"
        outs = []
        for i in range(len(cu_seqlens_q) - 1):
            qi = q[cu_seqlens_q[i]:cu_seqlens_q[i + 1]].transpose(0, 1)[None]
            ki = k[cu_seqlens_k[i]:cu_seqlens_k[i + 1]].transpose(0, 1)[None]
            vi = v[cu_seqlens_k[i]:cu_seqlens_k[i + 1]].transpose(0, 1)[None]
            outs.append(F.scaled_dot_product_attention(qi, ki, vi, scale=softmax_scale)[0].transpose(0, 1))
        return torch.cat(outs, dim=0).contiguous()

    def stub(name):
        # transformers asks importlib for a stub's spec; a module without one makes it raise.
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        return module

    flash = stub("flash_attn")
    flash.flash_attn_func = flash_attn_func
    flash.flash_attn_varlen_func = flash_attn_varlen_func
    flash3 = stub("flash_attn_interface")
    flash3.flash_attn_func = lambda *a, **k: (flash_attn_func(*a, **k),)
    flash3.flash_attn_varlen_func = lambda *a, **k: (flash_attn_varlen_func(*a, **k),)

    def refuse(*_a, **_k):
        raise RuntimeError("block-sparse attention is not part of this run")

    bsa = stub("longcat_video.block_sparse_attention.bsa_interface")
    bsa.flash_attn_bsa_3d = refuse
    sys.modules.update({"flash_attn": flash, "flash_attn_interface": flash3,
                        "longcat_video.block_sparse_attention.bsa_interface": bsa})


def clip_audio(speech, sample_rate, num_frames, fps):
    """The demo's cut and padding (lines 233-242): the clip plus one second, cut there and zero-padded to it."""
    duration = num_frames / fps + 1.0
    speech = np.asarray(speech, dtype=np.float32)[: math.ceil(duration * sample_rate)]
    missing = math.ceil((duration - len(speech) / sample_rate) * sample_rate)
    if missing > 0:
        speech = np.append(speech, np.zeros(missing, dtype=np.float32))
    return speech, duration


def window_indices(num_frames, audio_stride, available):
    """The demo's first-clip audio windows (lines 267-272): five rows around each frame, clamped to the features there are."""
    offsets = torch.arange(2 * 2 + 1) - 2
    centres = torch.arange(0, audio_stride * num_frames, audio_stride).unsqueeze(1) + offsets.unsqueeze(0)
    return torch.clamp(centres, min=0, max=available - 1)


def self_check():
    """Host-side preparation on synthetic data: no weights, no reference checkout."""
    speech, duration = clip_audio(np.ones(SAMPLE_RATE * 2, dtype=np.float32), SAMPLE_RATE, 93, 25)
    # 93 / 25 + 1 is 4.720000000000001 in floating point, so the demo's ceil keeps 75,521 samples (the engine's cut case has the same count).
    assert len(speech) == 75521 and abs(duration - 4.72) < 1e-9, (duration, len(speech))
    assert speech[:SAMPLE_RATE * 2].min() == 1.0 and speech[SAMPLE_RATE * 2:].max() == 0.0
    long_speech, _ = clip_audio(np.ones(SAMPLE_RATE * 10, dtype=np.float32), SAMPLE_RATE, 93, 25)
    assert len(long_speech) == 75521
    indices = window_indices(93, 1, 118)
    assert tuple(indices.shape) == (93, 5) and indices[0].tolist() == [0, 0, 0, 1, 2] and indices[-1].tolist() == [90, 91, 92, 93, 94]
    assert window_indices(93, 1, 50)[-1].tolist() == [49, 49, 49, 49, 49]
    print("self-check passed: audio cut and padding, window indices", flush=True)


def free(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def checkout_head(repo):
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except FileNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--repo", help="the pinned reference checkout")
    parser.add_argument("--checkpoint", help="the avatar release folder: base_model_int8 or base_model, loraA and loraB (1.6) or lora (1.5), scheduler")
    parser.add_argument("--base", help="the LongCat-Video folder: tokenizer, text_encoder, vae")
    parser.add_argument("--scheduler", help="the folder holding scheduler/ when the release folder does not (the demo reads <checkpoint>/scheduler)")
    parser.add_argument("--whisper",help="the whisper-large-v3 folder (config.json, preprocessor_config.json, model.safetensors)")
    parser.add_argument("--image")
    parser.add_argument("--audio")
    parser.add_argument("--out")
    parser.add_argument("--model-type", choices=("avatar-v1.5", "avatar-v1.6"), default="avatar-v1.6")
    parser.add_argument("--int8", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--negative-prompt", default=NEGATIVE_PROMPT)
    parser.add_argument("--resolution", choices=("480p", "720p"), default="480p")
    parser.add_argument("--frames", type=int, default=93)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--mix-steps", type=int, default=4)
    parser.add_argument("--mix-alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42, help="the demo's global_seed (42) plus rank 0")
    parser.add_argument("--noise", help="a float32 .npy of the starting latent; drawn and saved when absent")
    parser.add_argument("--separate", action="store_true", help="the demo's vocal separation (needs audio-separator and --separator-model)")
    parser.add_argument("--separator-model", help="the Kim_Vocal_2.onnx file, with --separate")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dump-steps", action="store_true")
    parser.add_argument("--dump-conditioning", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    for name in ("repo", "checkpoint", "base", "whisper", "image", "audio", "out"):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required")
    if args.separate and not args.separator_model:
        parser.error("--separate needs --separator-model")

    is16 = args.model_type == "avatar-v1.6"
    # The demo runs 1.6 as 1.5 with the LoRA mix (line 49) at 25 fps and audio stride 1 (lines 62-64), unguided when distilled (lines 54-57).
    fps, audio_stride = 25, 1
    device = torch.device(args.device)
    # torch 2.6 rejects a torch.device in the memory-stat calls ('Invalid device argument'): pass the integer index.
    # The caching allocator is created on CUDA's first use: reset_peak_memory_stats before that raises 'Invalid device argument'. Initialise CUDA first.
    torch.cuda.init()
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    if device.type != "cuda":
        parser.error("the reference's float32 regions are CUDA autocast; run it on a CUDA device")
    os.makedirs(args.out, exist_ok=True)
    started = time.time()
    seconds, peaks = {}, {}

    def mark(name):
        seconds[name] = round(time.time() - started, 2)
        peaks[name] = torch.cuda.max_memory_allocated(device_index)
        torch.cuda.reset_peak_memory_stats(device_index)
        print(f"[runner] {name} at {seconds[name]} s, peak {peaks[name] / 2**30:.2f} GiB", flush=True)

    sys.path.insert(0, args.repo)
    install_stubs()
    from transformers import AutoTokenizer, UMT5EncoderModel
    from diffusers.utils import load_image
    from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
    from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
    from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
    from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel
    from longcat_video.modules.quantization import load_quantized_dit
    from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor

    torch.cuda.reset_peak_memory_stats(device_index)
    tokenizer = AutoTokenizer.from_pretrained(args.base, subfolder="tokenizer")
    vae = AutoencoderKLWan.from_pretrained(args.base, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.scheduler or args.checkpoint, subfolder="scheduler")
    audio_encoder = get_audio_encoder(args.whisper, "avatar-v1.5").to(device)
    feature_extractor = get_audio_feature_extractor(args.whisper, "avatar-v1.5")
    pipe = LongCatVideoAvatarPipeline(tokenizer=tokenizer, text_encoder=None, vae=vae, scheduler=scheduler, dit=None,
                                      audio_encoder=audio_encoder, audio_feature_extractor=feature_extractor, model_type="avatar-v1.5")
    pipe.device = device

    # 1. The driving speech and its Whisper features, then Whisper gone.
    if args.separate:
        from audio_separator.separator import Separator
        from longcat_video.audio_process.vocal_separator import separate_vocals
        separator = Separator(output_dir=os.path.join(args.out, "vocals"), output_single_stem="vocals",
                              model_file_dir=os.path.dirname(args.separator_model))
        separator.load_model(os.path.basename(args.separator_model))
        speech, sample_rate = separate_vocals(separator, args.audio, duration=args.frames / fps + 1.0)
    else:
        import librosa
        speech, sample_rate = librosa.load(args.audio, sr=SAMPLE_RATE, mono=True)
    speech, _ = clip_audio(speech, sample_rate, args.frames, fps)
    np.save(os.path.join(args.out, "speech_16k_mono.npy"), speech.astype(np.float32))
    full_audio = pipe.get_audio_embedding(speech, fps=fps * audio_stride, device=device, sample_rate=sample_rate,
                                          model_type="avatar-v1.5", use_loudness_norm=not is16)
    assert not torch.isnan(full_audio).any(), "broken audio embedding"
    audio_emb = full_audio[window_indices(args.frames, audio_stride, full_audio.shape[0])][None].to(device)
    pipe.audio_encoder = None
    del audio_encoder
    free(device)
    mark("audio features")

    # 2. The prompt, once, then umT5 gone (unguided: no negative prompt is encoded).
    text_encoder = UMT5EncoderModel.from_pretrained(args.base, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
    pipe.text_encoder = text_encoder
    with torch.no_grad():
        encoded = pipe.encode_prompt(prompt=args.prompt, negative_prompt=args.negative_prompt, do_classifier_free_guidance=False,
                                     num_videos_per_prompt=1, max_sequence_length=512, dtype=torch.bfloat16, device=device)
    pipe.text_encoder = None
    del text_encoder
    free(device)
    encoded = tuple(None if value is None else value.detach() for value in encoded)
    pipe.encode_prompt = lambda **_: encoded
    mark("text encoded")

    # 3. The DiT with its LoRAs, on the card.
    if args.int8:
        dit = load_quantized_dit(args.checkpoint, subfolder="base_model_int8", cp_split_hw=[1, 1])
    else:
        dit = LongCatVideoAvatarTransformer3DModel.from_pretrained(args.checkpoint, subfolder="base_model", cp_split_hw=[1, 1],
                                                                   torch_dtype=torch.bfloat16)
    dit = dit.to(device).eval()
    if is16:
        dit.load_lora(os.path.join(args.checkpoint, "loraA", "lora.safetensors"), "dmd", multiplier=1.0, lora_network_dim=128, lora_network_alpha=64)
        dit.load_lora(os.path.join(args.checkpoint, "loraB", "lora.safetensors"), "opsd", multiplier=1.0, lora_network_dim=128, lora_network_alpha=64)
        dit.enable_lora_mix("dmd", "opsd", args.mix_alpha, args.mix_steps)
    else:
        dit.merge_lora(os.path.join(args.checkpoint, "lora", "dmd_lora.safetensors"), lora_key="dmd", multiplier=1.0,
                       lora_network_dim=128, lora_network_alpha=64)
    for network in getattr(dit, "lora_dict", {}).values():
        for lora in network.loras:
            lora.to(device)
    pipe.dit = dit
    mark("DiT loaded")

    # The decode runs inside generate_ai2v with the DiT still on the card: on a 24 GB card it then has about 1 GiB (measured: OOM in the Wan VAE's interpolate).
    # When the decode starts the DiT and its LoRAs are done with, so park them in host memory first (one segment per run here).
    own_decode = vae.decode

    def decode_with_dit_parked(*a, **k):
        if pipe.dit is not None:
            pipe.dit.to("cpu")
            for network in getattr(pipe.dit, "lora_dict", {}).values():
                for lora in network.loras:
                    lora.to("cpu")
            free(device)
            print("[runner] DiT parked in host memory for the VAE decode", flush=True)
        return own_decode(*a, **k)

    vae.decode = decode_with_dit_parked

    # 4. The starting noise: the demo's generator draws it in prepare_latents; it is drawn here the same way and saved.
    generator = torch.Generator(device=device).manual_seed(args.seed)
    own_prepare = pipe.prepare_latents
    noise_shape = {}

    def prepare_latents(*a, **k):
        if k.get("latents") is None:
            shape = (k["batch_size"], k["num_channels_latents"], (k["num_frames"] - 1) // pipe.vae_scale_factor_temporal + 1,
                     int(k["height"]) // pipe.vae_scale_factor_spatial, int(k["width"]) // pipe.vae_scale_factor_spatial)
            if args.noise:
                noise = np.load(args.noise)
                assert noise.dtype == np.float32 and noise.shape == shape, f"{args.noise} is {noise.dtype} {noise.shape}; this run needs {shape}"
                k["latents"] = torch.from_numpy(noise.copy()).to(device)
            else:
                k["latents"] = torch.randn(shape, generator=k["generator"], device=device, dtype=torch.float32)
            noise_shape["shape"] = list(shape)
            np.save(os.path.join(args.out, "noise.npy"), k["latents"].float().cpu().numpy())
        result = own_prepare(*a, **k)
        if args.dump_conditioning:
            np.save(os.path.join(args.out, "input_latent_step00.npy"), result.float().cpu().numpy())
        return result

    pipe.prepare_latents = prepare_latents
    if args.dump_conditioning:
        np.save(os.path.join(args.out, "text_embeddings_step00.npy"), encoded[0].float().cpu().numpy())
        np.save(os.path.join(args.out, "text_mask_step00.npy"), encoded[1].float().cpu().numpy())
        np.save(os.path.join(args.out, "audio_embedding_step00.npy"), audio_emb.float().cpu().numpy())

    step_seconds = []
    own_step = scheduler.step
    last = [time.time()]

    def step(*a, **k):
        result = own_step(*a, **k)
        torch.cuda.synchronize(device)
        now = time.time()
        step_seconds.append(round(now - last[0], 3))
        last[0] = now
        index = len(step_seconds) - 1
        if args.dump_steps:
            os.makedirs(os.path.join(args.out, "steps"), exist_ok=True)
            np.save(os.path.join(args.out, "steps", f"step_{index:03d}.npy"), result[0].detach().float().cpu().numpy())
        print(f"[runner] step {index} {step_seconds[-1]} s", flush=True)
        return result

    scheduler.step = step
    image = load_image(args.image)
    last[0] = time.time()
    with torch.no_grad():
        output, final = pipe.generate_ai2v(image=image, prompt=args.prompt, negative_prompt=args.negative_prompt, resolution=args.resolution,
                                           num_frames=args.frames, num_inference_steps=args.steps, text_guidance_scale=1.0,
                                           audio_guidance_scale=1.0, output_type="both", generator=generator, audio_emb=audio_emb,
                                           use_distill=True)
    mark("denoised and decoded")
    np.save(os.path.join(args.out, "final_latent.npy"), final.float().cpu().numpy())
    video = (output[0] * 255).astype(np.uint8)  # the demo's conversion, line 330
    from PIL import Image
    for index, frame in enumerate(video):
        Image.fromarray(frame).save(os.path.join(args.out, f"frame_{index:03d}.png"))
    mp4 = None
    try:
        from longcat_video.audio_process.torch_utils import save_video_ffmpeg
        save_video_ffmpeg(torch.from_numpy(video), os.path.join(args.out, "video"), args.audio, fps=fps, quality=10)
        mp4 = os.path.join(args.out, "video.mp4")
    except Exception as error:  # ffmpeg absent: the PNGs are the record
        print(f"[runner] no mp4: {error}", flush=True)

    import resource
    report = {
        "reference_head": checkout_head(args.repo),
        "differences_from_the_demo": ["SDPA in place of flash-attn", "one process without torch.distributed",
                                      "umT5 and Whisper freed before the DiT is loaded",
                                      "vocal separation " + ("on (the demo's separate_vocals)" if args.separate else "off")],
        "arguments": vars(args),
        "latent_shape": noise_shape.get("shape"),
        "height_width": [int(video.shape[1]), int(video.shape[2])],
        "frames_written": int(video.shape[0]),
        "lora_mix": getattr(dit, "lora_mix_config", None),
        "seconds": seconds,
        "step_seconds": step_seconds,
        "peak_gpu_bytes": peaks,
        "peak_host_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mp4": mp4,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
    }
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(json.dumps({"frames": report["frames_written"], "steps": len(step_seconds), "seconds": seconds}), flush=True)


if __name__ == "__main__":
    main()
