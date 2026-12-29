# Comfy-Org rollout pins

Use [model status](MODEL_STATUS.md) for coverage, [parity records](PARITY_VERIFICATION.md) for results
and the [roadmap](ROADMAP.md) for work. These are **targets** from the 2026-11-01 Hugging Face snapshot,
engine `9204de77a` (2.0.0-alpha.398). Test each merge candidate on current main. Record both SHAs and
the HF revision. Recheck the row if its pin changes.

## Completion

Full coverage requires every official and ComfyUI feature on real weights. For partial support name
each `NotSupportedException` and the verified core path. For blocked rows give the reason and remedy.

- Lock the device and check for competing processes during and after each GPU or Swarm batch.
- Set `HARTSY_REQUIRE_REAL_WEIGHTS=1`. Require a nonempty test manifest. Reject skips, backend guards,
  zero passes and missing tests.
- Require exact CLI and HTTP results. Compare decoded pixels (all layers), frames, PCM, raw vision
  arrays, mesh vertices and faces, splat arrays or token IDs.
- Vision, 3D and interpolation target CLI and HTTP. Record any missing Swarm route. Depth Pro 2
  single-image metric depth also targets `HartsyInferenceMetricDepth` (2026-12-03).

## Target repositories

| Repo @rev | Files / variants | Target |
|---|---|---|
| Fibo-2.0 @4742d4bec4 | dev and edit-turbo × bf16/int8; turbo LoRA; qwen3vl-4b; flux2-vae | Swarm |
| MOSS-Image @530a4c94f9 | base and sft × bf16/int8; edit and colour/depth LoRAs; qwen3.5-9b bf16/int8/w4a8-gptq; flux2-vae (+small) | Swarm |
| MiniMax-H3 @912b6e38b2 | 39 files, checklist below | Swarm |
| Real-ESRGAN @5fd49b7b27 | RealESRGAN_x4plus | Swarm upscale |
| Flux-2-Klein-9B @1138ce884c | qwen3-8b bf16/fp8mixed/fp4mixed; flux2-vae; DiT from BFL | Swarm |
| OneReward @77a4042ca2 | Fill transformer bf16/fp16/fp8; object-removal LoRA | Swarm |
| Qwen-Image-InstantX-ControlNets @90cf72c3b0 | Union, Inpainting | Swarm |
| Bernini-R @f7fd9812e5 | wan2.1 1.3B; wan2.2 high/low × fp16/fp8/int8/mxfp8 | Swarm |
| stable-audio-open-1.0 @3eb100708b | single checkpoint | Swarm music |
| Qwen-Image-DiffSynth-ControlNets @5ad28a1b22 | canny, depth, inpaint patches; union LoRA | Swarm |
| stable-diffusion-3.5-controlnets @714fda3718 | large blur, canny, depth | Swarm |
| USO-1.0 @5665f42499 | DiT LoRA; projector patch | Swarm |
| T2I-Adapter @db8c05084d | 18 files: sd14v1, sd15v2, coadapter-* | Swarm |
| stable-diffusion-2.1 @a3feb9bf86 | 768 ema/nonema (.ckpt, .safetensors); 512-inpainting | Swarm |
| stable-diffusion-2.1-unclip @e1d3c1d908 | unclip-h, unclip-l (.ckpt) | Swarm |
| lotus @39a199245c | lotus-depth-d-v1-1 | CLI/API |
| Cosmos-Predict2 @bc1946fd79 | 2B and 14B × t2i and video2world (480/720 × 10/16 fps) | Swarm |
| Anima-LLLite @5b79999eea | 10 patches: any-test ×4, depth, inpaint v1/v2, lineart, pose, scribble | Swarm |
| Qwen-Image-Layered @02130716aa | bf16, fp8mixed; RGBA VAE | Swarm |
| LongCat-Image @d49457a376 | base, edit, edit-turbo | Swarm |
| JoyAI-Image-Edit @8010e7b4c2 | DiT bf16/int8; qwen3vl-8b bf16/int8; wan2.1 VAE | Swarm |
| NewBie-Image-Exp0.1 @ae96af8db0 | DiT; gemma-3-4b; jina-clip-v2 | Swarm |
| Ovis-Image @b7d0cb855e | DiT; ovis-2.5 | Swarm |
| HiDream-O1-Image @7b75f4cd7e | full and dev × bf16/fp8/mxfp8 | Swarm |
| PixelDiT @f1aa9118da | 24 PiD decoders (flux1, flux2, qwenimage, sd3; 512/1024; 4-step; bf16/int8/mxfp8) | Swarm |
| Depth-Anything-3 @8265be0701 | small, base, mono-large, metric-large | CLI/API |
| Frame-Interpolation @aa7009be4d | rife 4.25/4.26 (lite, heavy), film_net | CLI/API |
| MoGe @1484985258 | moge-1 vitl, moge-2 vitl-normal, moge-3 vitl/vitg | CLI/API |
| BiRefNet @884af709e9 | birefnet; lucida | CLI/API |
| BiRefNet-v2 @cdde562a53 | dis5k, cod, hrsod, lite-dis5k (bf16) | partial CLI/API |
| mediapipe @f787efc1ad | face detector fp32 | CLI/API |
| marigold-v2-0 @c304e4370a | Qwen-Image-Edit-2509 int8; albedo, depth, normals × (LoRA + embedding + VAE) | CLI/API |
| SDPose @acb43fbe81 | wholebody; rt_detr_v4-x-hgnet fp16/fp32 | CLI/API |
| sam3.1 @7bb8374780 | multiplex fp16 | CLI/API |
| HuMo @41dae81448 | 1.7B fp16; 17B fp16/fp8; whisper-large-v3 | Swarm |
| SCAIL-2 @fe3c728bc7 | 14B × fp16/fp8/int8/mxfp8/nvfp4-mix; DPO and relight LoRAs | Swarm |
| Wan-Dancer @507e392c8e | 14B global, local (fp8) | Swarm |
| Causal-Forcing-Framewise @d9f57daa65 | single DiT | Swarm |
| Hunyuan-Video-1.5 @1405a2b738 | 25 DiTs: 480/720 t2v/i2v, cfg- and step-distilled, 1080p SR, capybara; sigclip | Swarm |
| Mochi-Preview @ed4b8585dc | DiT bf16/fp8; all-in-one fp8; t5xxl; VAE | Swarm |
| void-model @f9c9e56592 | pass1, pass2; RAFT; t5xxl; CogVideoX VAE | CLI/API |
| stable-audio-3 @75aad88362 | medium, small-music, small-sfx (+ base); t5gemma | Swarm music |
| Ming-3.0-TTS @fde007af92 | tts-tiny int8 ConvRot | AudioLab |
| Hunyuan-3D-2.1 @d28dcff0eb | single checkpoint | CLI/API |
| TRELLIS.2 @430a9d09b2 | DiT bf16/int8; shape and texture VAEs; dinov3-L | CLI/API |
| Pixal3D @f37641be37 | single and multiview × bf16/int8; TRELLIS.2 VAEs; dinov3-L | CLI/API |
| Idol @edb29d75b6 | DiT; dinov3-H; flux2-vae; decoder (TripoSplat fine-tune) | CLI/API |
| sam-3d-body @7c974aea58 | dinov3 bf16/int8 | CLI/API |
| Qwen3.8-27B @15daf09dbe | w4a8 | LLMAssistant |
| Ming-Image @93804ff374 | design and design-layer × bf16/int8; ling-mini-2.0 bf16/int8/w4a8; VAE | Swarm |

### MiniMax-H3 files

| Group | Files |
|---|---|
| FL2VA DiT | bf16, int8 ConvRot, pruned bf16, pruned fp8-scaled, pruned int8 ConvRot, pruned w6a8 |
| Ref2VA DiT | bf16, int8 ConvRot, pruned bf16, pruned fp8-scaled, pruned int8 ConvRot, pruned w6a8 |
| Effect embeddings (10) | art_is_explosion, blooming_flowers, bullet_time, dark_magic, fire_breath, four_seasons, kiss_camera, spiral_ascent, storm_magic, truman_show |
| LoRAs (5) | fl2v turbo 4-step v1.0 768p, fl2v turbo 8-step v1.0, ref2v turbo 4-step v0.1, pika flex fl2va v1, pika flex ref2va v1 |
| Fun ControlNet patches (4) | union pruned bf16/int8, union 2.0 pruned bf16/int8 |
| Text encoders (3) | qwen3vl-32b bf16, int8 ConvRot, nvfp4-awq |
| VAEs (5) | audio fp32, sol fp16/int8, video fp16/int8 |

## Baseline for the catalog and Swarm mapping audit

| Repo @rev | Repo @rev | Repo @rev | Repo @rev |
|---|---|---|---|
| ACE-Step @ea4f3d349e | ACE-Step-1.5 @371bb1680f | Boogu-Image @8606e7df2f | Chroma1-HD @595f6c4194 |
| Chroma1-Radiance @a94a9efb87 | CLIP-ViT-H-14-laion2B-s32B-b79K_repackaged @b1aee1a783 | ERNIE-Image @50509a88bc | Flux-1-Dev @10cf201a3d |
| Flux-1-Kontext-Dev @795e390e4a | Flux-1-Krea-Dev @d9d7c421e6 | Flux-1-Redux-Dev @b23a47a2b6 | Flux-1-Schnell @d31e040670 |
| Flux-2-Dev @9630c1b4b6 | Flux-2-Klein-4B @5b3abca5c0 | gemma-4 @63d0f7c476 | HiDream @942970a008 |
| Hunyuan-3D-2.0 @15c2937a84 | Hunyuan-Image-2.1 @78cfe74376 | Hunyuan-Video @533a43813f | Ideogram-4 @2aa6c75ce6 |
| Krea-2 @1171f4dc7e | Lens @393618fd7d | ltx-2 @ccde4ba417 | ltx-2.3 @f20f3a5437 |
| Lumina-Image-2 @5b072540ef | Mage-Flow @6ff68fbf3c | MiniMax-Music-3 @9e364ccd29 | OmniGen-2 @babe908cd4 |
| Qwen-Image @1f12b17be1 | Qwen-Image-2.1 @aacf31a6d4 | Qwen-Image-Edit @f68ace85e6 | Qwen3-VL @02f0d3eefb |
| Qwen3.5 @5d50a2252b | RT-DETR @8d913979f8 | SeedVR2 @df48879708 | sigclip_vision_384 @5421dab312 |
| stable-diffusion-1.5 @9cfd069101 | stable-diffusion-3.5 @934251d1e6 | Wan-2.1 @123acf1cc7 | Wan-2.2 @ee6f4a4073 |
| Wan-Animate-2 @e7181fe189 | YuE2 @2f76ca75e6 | Z-Image @94d47a468e | Z-Image-Turbo @6fc90a3b1b |

Known gaps from the sweep audit:

- **Catalog:**
  - no Flux.1 Fill entry;
  - no Wan 2.2 A14B entry or low-noise expert role;
  - `flux2` lists Dev only;
  - Chroma Radiance is not CLI-drivable.
- **Hunyuan-Image-2.1:** the ByT5 glyph branch is never run because the pipeline passes null. That is fixed in P3 and
  shared with Hunyuan-Video-1.5.
- **Hunyuan-3D-2.0:** the open mesh defect is fixed in P10, before 2.1.
