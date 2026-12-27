# Loxi-Edit reference and integration notes

The [official release](https://github.com/Soul-AILab/Loxi-Edit/tree/94e91ee5edc5d67ac985325dc48250caa17b8c24)
edits a driving video using one reference character. The [paper](https://arxiv.org/abs/2612.12697)
and [model card](https://huggingface.co/Soul-AILab/Loxi-Edit/tree/e1b108f9da487a4a7cc8cf5b11abf4964e7c7825)
describe a four-step autoregressive model. Start with an offline file and a single authorized reference.
The [offline service](../../src/HartsyInference.Engine/Services/LoxiEditService.cs) accepts one reference
and a constant-rate clip. Keep the model out of live controls. Hair and speech motion can drift.

## Running the offline service

Place the two official noise folders beside `Wan2.1_VAE.pth` and the Git release's `replace.npz`.
Supply an exclusively reserved backend, a local snapshot directory and a writable scratch directory.
The default decoder requires FFmpeg and ffprobe. Pass a configured decoder for explicit tool paths.

```csharp
LoxiEditService service = new(backend, directory, scratch);
VideoRequest request = new()
{
    Prompt = "", ReferenceImages = [portrait], DrivingVideo = clip,
    Width = 256, Height = 448, Seed = 43,
};
LoxiEditResult result = await service.EditAsync(request, writeFrame, cancel);
```

Use a zero-start, unrotated, eight-bit YUV420p MP4 or WebM. The service fits the reference on white,
center-crops the video and emits silent, ordered RGB frames from a worker. Choose dimensions divisible
by 16. The synchronous callback can apply backpressure. Commit the output only after success, using
the returned FPS and frame count. The first group needs five frames and each later group needs four.
The result reports unused frames from an incomplete group. Seeded noise uses NumPy's RandomState
sequence. For upstream comparisons, save the draws because Torch uses a different RNG.

See the [video evidence](../Checklists/PARITY_VERIFICATION.md)
for the measured scope.

## Checkpoint inventory

Hugging Face metadata checked on 2026-12-26. Each link pins the exact revision. Byte counts and
SHA-256 values come from LFS metadata, without downloading the weights. All five repositories reported
ungated access. Licenses below are card labels. Check the underlying terms before redistribution.
Use the official BF16 pair for the first reference. Its
[configuration](https://huggingface.co/Soul-AILab/Loxi-Edit/blob/e1b108f9da487a4a7cc8cf5b11abf4964e7c7825/high_noise_model/config.json)
says WanModel and t2v even though the driver uses fixed editing context. Generic Wan detection alone
cannot identify this recipe.

The [context file](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/replace.npz)
is a separate 459,020-byte Git blob `6c809c738a5192c4650018661205cfbe488bc738`. Verify its bytes before
accepting an alternative copy. The two experts, original VAE and this context total 6,184,223,556 bytes.

### [Soul-AILab/Loxi-Edit](https://huggingface.co/Soul-AILab/Loxi-Edit/tree/e1b108f9da487a4a7cc8cf5b11abf4964e7c7825)

Card license apache-2.0.

| File | Bytes | SHA-256 |
|---|---:|---|
| `Wan2.1_VAE.pth` | 507609880 | `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981` |
| `high_noise_model/diffusion_pytorch_model.safetensors` | 2838077328 | `44448b5587802054b9d4e183ac39677591a1e243b25a64d7cb715a6a3c09d416` |
| `low_noise_model/diffusion_pytorch_model.safetensors` | 2838077328 | `4dfdbd832ac4d2eaa2900cd0dc03e42f3a3d8e74d7a11b386b1dec543326203a` |

### [locraftapp/loxi-edit-fp8](https://huggingface.co/locraftapp/loxi-edit-fp8/tree/935b1a16458dce5d2e0b8218564d54d4243d42fc)

Card license apache-2.0.

| File | Bytes | SHA-256 |
|---|---:|---|
| `lightvaew2_1_bf16.safetensors` | 16090518 | `b0684f7e4099d2c0f4799502230737596d290631c2f5a7d8491149fea0532f7c` |
| `loxi_high_fp8_e4m3.safetensors` | 1382889232 | `bb6ceffe264add181ef95ad4eba6d3141b00974f49397c3e21c9de9c8a74c2ae` |
| `loxi_low_fp8_e4m3.safetensors` | 1382889232 | `0849186a5757755d0c994845afc6209b50cb5f4ef5abc2443e1e8f367e670e88` |
| `wan21_vae_bf16.safetensors` | 253806246 | `a506bb08599a262f843f9c13c9a8c17e4ebdb07cc0e3612e19f79f29f9db1669` |

### [smthem/Loxi-Edit-int8](https://huggingface.co/smthem/Loxi-Edit-int8/tree/eb1a5ee3f767a9d72b3b95dc146047136f88fea1)

Card license mit.

| File | Bytes | SHA-256 |
|---|---:|---|
| `loxi_high_int8_convrot.safetensors` | 1448905744 | `9e880db6a6b674c24a9d545ef2aabdf3fda4eeb6ae3dc016220f3cfa304ccfcf` |
| `loxi_low_int8_convrot.safetensors` | 1448905744 | `592a7f93333347ba0919a258fb874af4743fbe51c9df974f5d287f3662b6ec76` |

### [locraftapp/loxi-edit-mlx](https://huggingface.co/locraftapp/loxi-edit-mlx/tree/60f085d7583a6ddbf71cf992f3cd4ba92f652494)

Card license unspecified.

| File | Bytes | SHA-256 |
|---|---:|---|
| `lightvaew2_1_bf16.safetensors` | 16090518 | `b0684f7e4099d2c0f4799502230737596d290631c2f5a7d8491149fea0532f7c` |
| `loxi_high_mlx_int8_g64.safetensors` | 1461061400 | `b060de954de3559999df183480983a1bff44e867d0c52e9e9793a65ee18bdca8` |
| `loxi_low_mlx_int8_g64.safetensors` | 1461061399 | `0f3df56991b803144f0030d9546e19a2eb2b4cb832f06badc7601ca44dc85a65` |
| `wan21_vae_bf16.safetensors` | 253806246 | `a506bb08599a262f843f9c13c9a8c17e4ebdb07cc0e3612e19f79f29f9db1669` |

### [DeepBeepMeep/Loxi-Edit](https://huggingface.co/DeepBeepMeep/Loxi-Edit/tree/b0738f0b83edd904c5d4e73727d724ed21e51e14)

Card license apache-2.0.

| File | Bytes | SHA-256 |
|---|---:|---|
| `loxi_edit/replace.npz` | 459020 | `ceb694fb86b7dcca4acf7e97ad4ab75c12fb5a8d03cd923fe3d62045d20da93d` |
| `loxi_edit_high_noise_bf16.safetensors` | 2838077328 | `44448b5587802054b9d4e183ac39677591a1e243b25a64d7cb715a6a3c09d416` |
| `loxi_edit_high_noise_int8_convrot.safetensors` | 1448921221 | `95b97bc2250ab09cf8c1b8e2bb5fd064d1e477bd3a0b376bf70926f3dce6709a` |
| `loxi_edit_high_noise_nvfp4.safetensors` | 837156184 | `d377b8daac312e3413e94421f9d629e06f164449cf8c9bb65d637447a1c835e0` |
| `loxi_edit_high_noise_w4a4_convrot.safetensors` | 793663864 | `3405a9c40b6b20e9190e5f32b9d7734793d9c93338309cfc4429a16a0edd0783` |
| `loxi_edit_high_noise_w4a8.safetensors` | 839994370 | `dd1163fbf8b1669bab9bd43d76880605ea6573722c9aa6631664064571535ce1` |
| `loxi_edit_low_noise_bf16.safetensors` | 2838077328 | `4dfdbd832ac4d2eaa2900cd0dc03e42f3a3d8e74d7a11b386b1dec543326203a` |
| `loxi_edit_low_noise_int8_convrot.safetensors` | 1448921221 | `8d75c2cb924293f85fe58f0098bac3c778c7c7dae085ee56bdbe88ddda48b8cd` |
| `loxi_edit_low_noise_nvfp4.safetensors` | 837156184 | `cd6faa88f1a6821a5db125e31f09d304d5e900070b0dbc72cd8a602539f804d7` |
| `loxi_edit_low_noise_w4a4_convrot.safetensors` | 793663864 | `fb328f265361bcf3998722ccd61e03747645c320070c367163b680b019583a74` |
| `loxi_edit_low_noise_w4a8.safetensors` | 839994370 | `b99a2916d63f31f1874b1bc4cdf8a963ee37b9e863bc502b1f33d4e8fb40c6ac` |

No dedicated GGUF or Comfy-Org, Kijai or city96 repack surfaced in the repository-name search.
The FP8, ConvRot, MLX and NVFP4 labels above describe candidate formats. Their tensor layouts and
output quality have not been checked.

## Reference contract

Use [the single-process driver](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/eval_loxi_edit.py)
with one pass for the baseline. Its default is 832 pixels high by 480 wide, both multiples of 16.
The reference is fit inside a centered white canvas. The driving frames use a centered crop.
Use RGB in [-1, 1], preserve source FPS and compare saved tensors with the same random inputs.
The driver seeds PyTorch with 43. A matching integer seed alone does not imply matching draws.

- The reference driver imports the codec from lightvae but explicitly sets `use_lightvae=False`.
  Establish the full Wan 2.1 VAE path before trying other codecs or TensorRT. Keep encoder and decoder
  histories across chunks and clear both between clips. Encode the reference separately.
- For N driving frames the driver processes floor((N - 1) / 4) chunks. Require at least five frames.
  The first consumes five frames and yields two latent times. Each later four-frame block adds one.
  Surface a trailing incomplete group to the caller. Do not silently change the advertised duration.
  [LoxiClipPipeline](../../src/HartsyInference.Diffusion/Pipelines/LoxiClipPipeline.cs) reports both
  counts before processing via Plan and again after Run. The caller supplies owned RGB groups of
  one, then four frames and consumes decoded groups synchronously. The encoder normalizes latent
  means and the decoder reverses that transform. Do not normalize again at the sampling boundary.
- The codec grid is H/8 by W/8 with 16 channels. Each latent time contributes (H/16)(W/16) tokens.
  The trunk has 30 blocks, width 1,536, 12 heads of 128, FFN width 8,960 and epsilon 1e-6.
  Conditioning comes from the context array in replace.npz, cast to BF16. The interface exposes no
  text encoder, free prompt, negative prompt, classifier-free guidance or separate mask.
- At 1000 and 937.5 use the high-noise model. At 833.3333 and 625 use the low-noise model.
  The boundary is 834. For normalized time t the velocity prediction v gives x0 = x - t v.
  For next time u, mix (1 - u) x0 with u times fresh Gaussian noise. The endpoint is zero.
  Preserve the random draw at the endpoint when comparing the next chunk's noise stream.
  [LoxiChunkSampler](../../src/HartsyInference.Diffusion/Schedulers/LoxiChunkSampler.cs) follows
  [the driver](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/eval_loxi_edit.py#L347-L405)
  in F32. Only the generated slots change between steps. Use FlowRefineSchedule for the sigma
  values alone. Its deterministic update would reuse the previous noise. The sampler instead
  mixes the clean estimate with a fresh draw each time. BF16 rounding on CUDA remains unverified.
- The internal [Wan session](../../src/HartsyInference.Diffusion/Models/Denoisers/WanVideoTransformer.Loxi.cs)
  borrows both loaded experts for one clip. It [pads the fixed context before projection](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/wan/modules/model_loxiedit.py#L652-L656)
  because the biased projection maps zero input rows to nonzero features. Each expert has its
  own projected context. Both experts share one ordered history per layer. Abandon the whole clip
  on failure or cancellation because the layer histories can be at different steps.

## Attention and rollover

The [attention block](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/wan/modules/model_loxiedit.py#L271-L339)
caches normalized keys **before** rotation, plus values. Each of four steps owns a separate bank in
each layer. The BF16 payload is 4 × 30 × 2 × 8 × 1,560 × 12 × 128 × 2 = 9,201,254,400 bytes at
either orientation of 832 by 480, before weights, activations and codec state.

Let R be the reference, G the generated stream and D the driving stream. Numbers denote latent times.
The last D slot is temporary and is overwritten when the next G arrives.

| Start time | Current queries | Keys used by attention | Persistent slots after this call |
|---|---|---|---|
| 0 | R G0 G1 D0 D1 | R G0 G1 D0 D1 | R G0 G1 |
| 2 | G2 D2 | R G0 G1 G2 D2 | R G0 G1 G2 |
| 5 | G5 D5 | R G0 G1 G2 G3 G4 G5 D5 | R G0 G1 G2 G3 G4 G5 |
| 6 | G6 D6 | R G0 G2 G3 G4 G5 G6 D6 | R G0 G2 G3 G4 G5 G6 |
| 7 | G7 D7 | R G0 G3 G4 G5 G6 G7 D7 | R G0 G3 G4 G5 G6 G7 |

At rollover preserve slots 0 and 1. Copy slots 3 through 6 to 2 through 5 with overlap-safe semantics.
Write the current G and D at 6 and 7. After steps 2 and 4, copy slots 2 through 7 into the preceding
step's bank, for K and V in every layer. Leave the two anchors local to their original steps.
An 11-chunk simulation with unique labels for layer, step, K/V and time agreed with an independent
history list at each read. This tests indexing only.

### Match query and key positions

Use three axis widths 44, 42 and 42 with theta 10,000, plus a full-width source rotation of 0 for G,
1 for D and 2 for R. Time coordinates stop advancing after slot 5. The first chunk uses the same
query and key tables. Subsequent chunks need different tables.

At start 2 the [official driver](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/eval_loxi_edit.py#L365-L398)
builds five key groups, R G0 G1 G2 D2. Only the generated positions use a prefix.
The driving slice covers the current position on both Q and K. At start 6 the driver reuses the
last tables from start 5. Eight active key groups use rotations R G0 G1 G2 G3 G4 G5 D5.
The data occupying those slots have advanced, so G2 now uses the time-one rotation while G6
and D6 both use time five. The [custom ComfyUI sampler](https://github.com/smthemex/ComfyUI-LoxiEdit/blob/6276d2eaec722b5dda5359d45a82db2ea6ea258f/loxi_sampler.py#L141-L158)
selects the same slices. Check rotations at start 2 and rollover separately from first-chunk parity.

## Coverage and reuse

The [custom nodes](https://github.com/smthemex/ComfyUI-LoxiEdit/blob/6276d2eaec722b5dda5359d45a82db2ea6ea258f/nodes.py)
take two MODEL inputs and a specialized VAE loader. The node defaults to 448 high by 256 wide.
The pinned [ComfyUI core](https://github.com/Comfy-Org/ComfyUI/tree/42fcf290e59d10fc02f0ffeda9a2be8232402b88)
Wan implementation, detection, supported-model registry and Wan nodes had no Loxi identifier.
The [Diffusers tree](https://github.com/huggingface/diffusers/tree/0fe91f0368fa636e43701120873fd4270a2e0915)
had no Loxi-named pipeline. SwarmUI core at 786a93a50 and its HartsyInference backend at 7c6742259
had no dedicated match in source and ModelSupport respectively. Live model enumeration with the files
present remains untested.

| Feature | Official | Custom nodes | Core ComfyUI / Diffusers / SwarmUI | Engine next step |
|---|---|---|---|---|
| One reference + driving clip | Yes | Yes | No dedicated path found | Require both inputs |
| Four-step dual expert pair | Yes | Yes | Generic Wan loading only | Pin identity and step count |
| Causal edit with bounded history | Yes | Yes, same K slice | No dedicated path found | Check first and rolling windows |
| Live input and latency | Separate performance claim | File workflow | Unverified | Defer until measured |
| Text-only, mask, multi-reference, ControlNet, LoRA, regional or style controls, upscale, audio | No such driver controls | No such sampler inputs | Generic features do not imply compatibility | Refuse unsupported inputs |

- Follow [BerniniRecipe](../../src/HartsyInference.Engine/Recipes/Video/BerniniRecipe.cs) for separate
  request and sampling rules over Wan loading. Use VideoService.PlanAsync before model or device work.
  Bind both expert identities, context, codec, frame grid, size, cache estimate and supported controls
  to the plan. Do not infer identity from the t2v label.
  [LoxiEditPlan](../../src/HartsyInference.Engine/Planning/LoxiEditPlan.cs) checks these rules
  against inspected metadata before registration. It preserves the probed frame rate, uses source
  dimensions unless specified, and reports the completed prefix and the unused part of the requested
  range. The estimate covers retained F32 K/V alone. The two experts and VAE use the Soul-AILab
  digests. The context matched the original Git blob. The service uses VideoCheckpointHashCache
  for both experts and the codec, hashes the context directly and rechecks file stamps. A successful metadata check alone cannot authorize model loading.
- Inspect Wan21VaeEncoder, Wan21VaeDecoder and Wan21VaeLatentNorm against the codec at the first
  one-frame input and each four-frame continuation. Validate normalization and causal padding.
- Reuse [WanRope](../../src/HartsyInference.Diffusion/Models/Denoisers/DiTBlocks/WanRope.cs).
  BuildSourceCosSin on a 30 by 52 grid for six G times, six D times and one R frame matched
  an independent NumPy complex F64 calculation within 5.88e-8 over 5,191,680 F32 entries,
  including duplicated pair components. This isolates table construction from slot selection.
- [WanVideoBlock](../../src/HartsyInference.Diffusion/Models/Denoisers/DiTBlocks/WanVideoBlock.cs)
  rotates only Q when given a [Loxi window](../../src/HartsyInference.Diffusion/Models/Denoisers/DiTBlocks/LoxiAttentionCache.cs).
  The rewrite receives normalized, unrotated K from [AttentionLayer](../../src/HartsyInference.Core/Layers/Attention/AttentionLayer.cs)
  and rotates the gathered keys at their current positions. One cache serves one layer of one clip.
  Both steps of each expert read the same previous history. Storing only the later step's G rows
  implements the copy-back rule without retaining the temporary D rows. Four independent two-frame
  anchors and two four-frame histories take 16 persistent frame pairs per layer. This excludes the
  active window and its temporary tensors. F16 uses the same bytes per element as BF16 and F32 uses twice as many.

## Open checks

Confirm tensor names, layout and dtype on disk. Compare the model input, each step's predicted velocity,
layer K/V, codec state and decoded frames before and after rollover using identical saved noise.
Measure identity, motion, background preservation, seams and peak memory. Test cancellation and state
isolation across clips. Measure first frame and steady-state input-to-display latency on the intended
hardware before exposing live controls. None of the synthetic checks establish real video parity.
