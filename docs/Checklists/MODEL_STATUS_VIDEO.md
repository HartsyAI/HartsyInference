# Video and restoration

[Legend](MODEL_STATUS.md) · [Catalog](../SUPPORTED_MODELS.md) · [Evidence](Parity/Video.md)

| Model | What ran | Outstanding |
|---|---|---|
| [MiniMax-H3](#minimax-h3) | Dense audio and video, chaining, driving audio and orbit | Mask and guide release gates |
| [Wan](#wan) | 2.1/2.2 text, image, control, speech and animation variants | Per-variant reference comparisons |
| [Bernini-R](#bernini-r) | 1.3B and A14B pair, multiple tasks | A14B upstream comparison |
| [PixVid](#pixvid) | 1.3B 480p, CLI and API | Larger models and SwarmUI |
| [LTX](#ltx) | 0.9, 0.9.5 2B, 0.9.7 13B, 2.3 and 2.5 22B | Split checkpoints and optional decoder limits |
| [FastFrames](Parity/FastFrames.md) | S and L, including 81-frame clips | L motion quality, reference speed and SwarmUI |
| [MovieRoll](Parity/MovieRoll.md) | CUDA, CLI, SwarmUI and limited Vulkan | KV recompute, text error and long clips |
| [LongCat](Parity/LongCat.md) | Base and Avatar stages, INT8 on CUDA | Multi-speaker and full-chain checks |
| [Duo v1](Parity/Duo.md) | Tiny upstream comparisons, real CUDA conversations on synthetic inputs | Full released DiT parity and speed |
| [SeedVR2](#seedvr2) | Restoration, 3B and 7B | Full generation + restore in SwarmUI |
| [Cosmos](#cosmos-predict1-v2w) | DV encoder | Pixel decoding and CLI |
| HunyuanVideo 13B | 4090, 2026-07-02. Diffusers MMDiT stages ~1e-6 relL2. Swarm 1280×720, 17 frames, 10 steps. | Image conditioning |
| Kandinsky 5 Lite 2B | 4090, 2026-07-02. Coherent text-to-video. | Full numerical comparison |
| Lance 3B | 4090, 2026-07-21. Coherent CLI catalog run. | Full numerical comparison |

Output checks apply to the listed checkpoint and path. For each comparison use the named ledger,
[general video evidence](Parity/Video.md) or [timings](../../benchmarks/scoreboards/VIDEO.md).

[PixRenderer](../Research/PIXRENDERER_ARCHITECTURE.md) has a dedicated CUDA service for the streaming checkpoint
and RGB input. The maximum clip length is 161 frames. See the parity ledger for trained component checks.

[Loxi-Edit](../Research/LOXI_EDIT_ARCHITECTURE.md) has a dedicated offline service for the pinned two-expert release.
The first and later groups have a trained comparison. Character detail and mouth motion still need validation.

## MovieRoll

The released DiT, streaming VAE and text stages have separate comparisons. The product default
864×480×81 ran for seeds 7, 23 and 11 on a 4090. The user liked all three clips.
Pale scuffs also occur upstream. The CUDA repeated-text prompt reached 0.147 worst-token relative
RMS against a 0.1 limit. Check its effect on clips, the longer sampler against upstream and the
449-frame output. SwarmUI ran 33 frames at 480×272 on the final build. Test default size there.
Vulkan refused the F32 file at 24 GB. The F16 copy ran and missed its CUDA comparison bound.

## Duo v1

`duo-v1-causal`, `duo-v1-2-causal` and `duo-v1-distill` use MiniMax-H3 Ref2VA with a rank-128
adapter. CUDA ran random inputs. Recognition → Intent → Realization → decode ran on synthetic
inputs on a 4090 + 3060. Best mean real-time factor was 304 (215 to >500 s per 0.708 s).
The INT8 repack is optional. It saves host memory (3.5 GB versus 57 GB), with slower steps.
The six-block fc2 check passed, the twelve-block check failed and a BF16 control also
failed the proposed ratio. Retain the measured gates. No upstream quality claim.
See [weights and constraints](../Research/DUO_V1_WEIGHTS.md) and [engine runs](Parity/Engine.md).

## LongCat video and Avatar

- See [4090 results](Parity/LongCat.md#longcat-video-avatar-16-on-the-rtx-4090-run-details-2026-12-04)
  for Avatar 1.6 INT8. The F16 attention default differs from F32. Pin
  `numerics.longcatAttentionF16=false` for the latter. Compare lip sync and chained results
  to upstream. The 2026-11-27 BF16 load timing used `5d47bc32b41f545afb6d5ed8e45773b12ba7e118`.
- Multi-speaker comparison used tiny CPU weights. GGUF repacks and FP8 FFN weight checks
  alone cannot establish clip quality. The 1.5 folder run leaves catalog acquisition open.
  Full Vulkan execution needs memory or weight streaming.
- `numerics.longcatRefine=true` selects the 720p bucket on `longcat-video` or
  `longcat-video-distilled`. Supply `lora/refinement_lora.safetensors` separately from
  `meituan-longcat/LongCat-Video`. F32 resize, Lanczos init and VAE posterior mean differ
  from the reference. Only tiny CPU recipe checks are recorded.

## FastFrames

S reached 0.000531 latent and 0.00215 pixel relative RMS at 21 latent frames.
L reached 0.0087 and 0.03998 at four latent frames. Bounds were 0.04 and 0.10.
Backend and run date were missing in those two reports. SwarmUI loaded S via
`fastframes-s/kv_refiner.safetensors`. The longer L clip completed on a clean 4090
with frame-cache offload. Check L against upstream, motion over 81 frames,
the S generator conversion against direct upstream loading and the full Vulkan GPU suite.

## MiniMax-H3

A 12 GB 3060 produced coherent dense audio and video on 2026-08-03.
The model supports chaining and driving audio. The [orbit preset](../Research/H3_IMAGE_TO_SPLAT.md)
generates ring 1 only. Guide and AV denoise mask release remains gated.

**Quant formats verified (2026-09-18, 4090, 141f 512x288 seed 1, `acceleration None` / `attention Dense`).**
`fp8_scaled` and the `unsloth/MiniMax-H3-GGUF` **Q4_K** build both render the prompt coherently at 30 steps;
Q4_K's hash is bound in `VideoProfileManifest`. Measured with a two-point difference so load and decode cancel
(30-step minus 10-step wall time, over 20 steps): **fp8 10.39 s/step, Q4_K GGUF 5.20 s/step** — the GGUF is about
twice as FAST here, which is the opposite of what was expected from a build that dequantizes transiently per call.
The likely reason is residency, not arithmetic: the fp8 DiT preloads 19.4 GB into a 24 GB card while Q4_K needs
roughly 3.7 GB, so the headroom the fp8 run lacks is paid for elsewhere. That mechanism is inferred, not measured.
SSIM between the two 30-step clips is **0.4272** (PSNR 13.97 dB) — recorded, not a gate, and not a defect signal:
`h3_ssim.sh` documents that this metric is only meaningful against a gold run of the SAME pipeline and seed, and
two different quantizations diverge chaotically over 30 steps. Coherence was judged by opening the frames.

**Plain `Q2_K` from that repack rendered unusable output in one run**: it rendered a dark
repeating lattice with no subject where Q4_K renders the scene, at identical settings. The two files are
structurally identical (532 tensors, 212 BF16 + 102 F16 + 10 F32 either way, differing only in the format of the
same 208 weights) and — **as measured, before the Q4_K hash above was bound** — both planned as
`minimax-h3-unrecognized-base`, so neither the profile nor the container path was the variable. Re-running the
comparison today resolves Q4_K to `minimax-h3-fl2va-base-q4-k-gguf` and rejects the published Q2_K hash; to reproduce
the original conditions, compare before binding or against a Q2_K-only run. **Our CPU Q2_K decode equals gguf-py's
bit for bit on real blocks of this file, and its weights sit close to the Q4_K build's** (2026-12-16, evidence in
[video evidence](Parity/Video.md)),
so the file loads as published and the lattice most likely comes from 2-bit quantization of an already-pruned DiT.
Its sha256 (`696866a3…`) now plans as the `video.checkpoint.unusable_build` error. The Ref2VA Q2_K and `UD-Q2_K_XL`
are untested and stay unrecognized.

### Remaining work

- Decide a step floor or shift policy for low-step dense requests. At shift 12 and four
  steps, roughly 80% of denoising falls on the last jump. Preserve published profile schedules.
- Check 50-block streaming, per-request placement and packaging (`h3_vsa.ptx` in package
  and clean consumer output, extension pin and public engine version).

- **Linked-profile canaries:** run operator-provided PulpCut FL/Ref, LightX FL/Ref, DaSiWa Hybrid, and the
  exact Joey-ZS05 + LightX composition. Include one FL/T2VA and one Ref/Hybrid clip long enough to clear
  H3's roughly one-second audio onset; verify aligned geometry, execution summaries, mixed-reference row
  positions, and planning overhead below 1% on ordinary dense H3.
- **Remaining guides and AV-mask matrix:** run mixed positive/negative anchors, reference audio, short and
  `17n+5` clips, black/white edge masks, fixed-noise preservation, and legacy init/end parity on real weights.
  The dense continuous-mask internal canary passed. CLI manifest, HTTP live stream, and Swarm live
  generation remain pending. All-white masks must be exact no-ops. Keep the non-bypassable public release gate
  and capability suppression in place until the whole slice passes.

- Fun ControlNet-Union (`alibaba-pai/MiniMax-H3-Fun-Controlnet-Union`, `919a48acb525d...204eb02`)
  passed a CPU conversion check on 2026-08-31. Five blocks, 49 channels, layers 0/10/20/30/40.
  Base + branch requires ~27.7 GB resident. Test official FL2VA and rebased pruned branches,
  multi-control and windowing, zero strength and inpaint. Check injection layers, zero target-audio
  rows and explicit failure for incompatible sampler-mask combinations.

- **int8 ConvRot video VAE:** compare encode and decode against the BF16 VAE across target, guide, reference,
  mask, and control inputs. Require decoded-frame SSIM ≥0.995, no tile seam/hang, and ≥1.2x encode/decode
  speed with lower peak memory at 768p on the RTX 4090. No quantized-audio-VAE claim is permitted.

## SeedVR2

3B has per-stage comparisons and seven real clips on a 4090 (2026-08-01).
7B v1 NaDiT ran a released-weight smoke on 2026-08-02. These are restoration paths.
Listing the six restore parameters and generating a 25-frame LTX-2 clip without them
left the combined SwarmUI restore path untested.

## Wan

- TI2V-5B, T2V-1.3B/14B, I2V-14B and VACE-1.3B produced coherent clips on a 4090
  (2026-07-01/02). T2V-14B FP8 versus the ComfyUI-based layer reference had exact
  patch embedding, teacher-forced blocks ~1e-3, final relL2 4e-3.
- Wan2.2 S2V and Animate 14B ran on a 4090 on 2026-07-02.
  Still check S2V cache reuse and multi-clip motion, other variants’ numerical parity,
  real multi-GPU CFG and the AnimeGen-T2V release (no dedicated registration).

### Wan-Animate-2

The reported length-dependent divergence was a base/distill sampling mismatch (closed August 2026):
base uses 40 steps/CFG 3/log_scale 0; distill uses 6 steps/CFG 1/log_scale -1.3. At 77 frames,
384×640, both were sharp with correct sampling; dancing/static driver motion means were 19.12/1.55.
PoseStrength 1.0 matched the reference; the earlier 1.2 recommendation was retracted.

2026-08-22, RTX 4090, distill, seed 424650, ref_dany_portrait.png + drive_half.mp4:
480×800×61 completed with inspected sharp frames 2/30/58. Transient fused-attention OOM must not
permanently disable that path and force a larger materialized score matrix. Key-only bias is broadcast
from one row; query-tiled fallback supports it. Driving-cache dtype is selected once per generation
(auto/on/off) with feasibility preflight. DiT sharding is not wired and emits a warning.

- [ ] int8-convrot LoRA dequantize/add/requantize and full-weight diff/diff_b handling.
- [ ] Reproduce continue_motion chunk colour washout and validate a reference-anchor correction.
- [ ] Larger geometry: driving-cache memory remains the scaling limit; verify before claiming support.

## LTX

- 0.9 2B (`ltx-video-2b-v0.9.safetensors`, FP8 T5-XXL) ran 704×480×25 on a 4090,
  2026-07-01. Use decoder `latent·std_of_means + mean_of_means`.
  Image-to-video was checked only on base 0.9.

**Real-weight coherent output confirmed (2026-07-01, 4090):** `ltxv-13b-0.9.7-dev-fp8.safetensors` (fp8-resident, ~15 GB, no OOM on 24 GB with `CacheWeightCasts=false`) → sharp photorealistic 704×480×25f at 30 steps. Reuses the 0.9.5 timestep VAE (identical config) + `V097` transformer (48 layers, head_dim 128, cross 4096). fp8 velocities NaN-free; 8 steps under-denoises (dev model needs ~30). Prompt adherence looser than 2B (cfg/STG tuning item, not a pipeline bug); numeric parity pending; ~25 s/step (fp8 dequant per GEMM, host-glue-bound).

**Real-weight coherent output confirmed (2026-07-01, 4090):** `ltx-video-2b-v0.9.5.safetensors` → coherent cat-in-sunlit-garden (better prompt adherence than 0.9). Shares the 0.9 28-layer transformer; validates the **timestep-conditioned VAE decode path** (decode t=0.05 / noise 0.025) end-to-end. Required: a **0.9.5 VAE converter rename table** (`VAE_095_RENAME_DICT` — the 0.9 up_block regrouping would corrupt the 0.9.5 layout; selected via `IsTimestepVae`) + generalizing `LtxVideoVaeDecoder` to the residual channel-changing pixel-shuffle upsamplers (`upsampleFactor`/`upsampleResidual`, `time_embedder = 4·outC`, decoder_block_out_channels (256,512,1024)). Same faint striping artifact as 0.9; numeric parity pending. This VAE architecture is shared by the 13B (0.9.7).

- 2.3 (`ltx-2.3-22b-dev-fp8.safetensors`, Gemma-3-12B FP8) produced 25 frames
  with 48 kHz audio on a 4090, 2026-07-01. Tiny DiT config versus diffusers matched
  at ~1e-7 per block. Use split-half RoPE and denormalize audio latents.
  The superseded 19B checkpoint diverges architecturally.

### LTX-2.5 22B

**Real-weight prompt-faithful output confirmed 2026-08-12** on the official `int8_lean_convrot` DiT +
Gemma-4-12B: 704×480×25f with a soundtrack in ~80 s, each prompt rendering its own scene at a fixed seed.
Text path verified against ComfyUI 0.32 on the real checkpoints (tokenizer ids byte-exact, Gemma-4 tower
cosine 0.9999–1.0000/layer, DiT `attn2` within 0.07%). One real defect found and fixed getting there:
`prompt_adaln` was driven by the raw flow sigma instead of the ×1000-scaled timestep, mis-modulating text
K/V at every block and making output follow the seed rather than the prompt.

**Two quality defects fixed 2026-08-15**, both root-caused and pinned by regression tests: the sigma
schedule was missing ComfyUI's terminal stretch (`715ee947`, `LtxVideo2SigmaScheduleTests`), and the conv
VAE decoder forced `upsampleResidual`/`spatialReflectPad` true against the checkpoint's own config
(`7a141e93`). Quality parity with ComfyUI reached post-fix (1280×736×145f, matched 20 steps/cfg 3.0): both
engines produce clean, undistorted faces — a visual verdict, since the same seed takes a different RNG path
per engine. **Recommended profile: 1280×736, 20 steps, cfg 4.0, conv decoder, 24 fps.** Speed is not at
parity (7.2% slower warm at that profile) — numbers, the do-not-retry list, and hard perf ceilings live in
`benchmarks/scoreboards/VIDEO.md`, not here.

The [engine recipe](../../src/HartsyInference.Engine/Recipes/Video/LtxVideo2Recipe.cs)
runs distilled checkpoints in one pass by default with the baked eight-step schedule.
`numerics.ltx2TwoStage=true` opts into a half-grid base, ×2 latent upsample and three-step
refinement on distilled LTX-2.5 only.

The LTX-2.5 diffusion decoder is opt-in (`numerics.ltx2DiffusionVae`).
Measure DiT reload and activation ceilings without tiling before changing defaults.
Recheck the exact July split-VAE checkpoint. A successful later split run covers its own files.

## Cosmos-Predict1 V2W

`cosmos-predict1-5b-v2w` and `cosmos-predict1-13b-v2w` lack a CLI recipe.
DV8×16×16 versus `encoder.jit` reached pre-FSQ maxAbs 2.86e-5 and 31/32 exact IDs
(one F32 half-integer tie). FSQ [8,8,8,5,5,5], vocab 64000, epsilon 1e-3.
CPU structural and synthetic tests leave the decoder, released AR weights and full pixels open.
Check theta, fused QKV, cross-attention shapes, absolute positions, RoPE split and FSQ
against the AR checkpoint (~31 GB with T5-11B for the 5B run).

## Other open coverage

Full HunyuanVideo 1.5 and distilled super-resolution remain separate from MovieRoll.
Candidates include HuMo, SCAIL/2, WanDancer, Wan camera, FunControl2V, CausalAR, FlowRVS,
CogVideoX, Mochi 1, Stable Video Diffusion and Cosmos-Predict1 T2W.

### Bernini-R

Catalog ids `bernini-r-1.3b` and `bernini-r-a14b`; the family id `bernini-r` also serves any Wan checkpoint whose metadata says
`bernini_*`. Architecture, guidance modes and pins: [BERNINI_R_ARCHITECTURE.md](../Research/BERNINI_R_ARCHITECTURE.md).

**1.3B, RTX 3060 12 GB (Windows), seed 42, 40 steps, `wan2.1_bernini_1.3B_fp16.safetensors`, 2026-12-10.** Peak is the whole card,
about 1.3 GB of it other programs.

| Task | Size | Forwards per step | Step | Wall | Peak |
|---|---|---|---|---|---|
| Text to video (model defaults) | 848x480, 81 frames | 2 | 28.2 s | 1,254 s | 10.2 GB |
| Picture edit (delete a bicycle) | 848x848 | 2 | 2.4 s | 118 s | 7.9 GB |
| Video edit (add a snowman) | 640x352, 33 frames | 2 | 9.2 s | 415 s | 11.3 GB |
| Five reference pictures to video | 640x368, 33 frames | 3 | 11 s | 577 s | 11.3 GB |
| Video edit with a reference picture | 352x640, 33 frames | 4 | 16.4 s | 714 s | 8.0 GB |

The picture edit, the snowman and the five-picture clip ran before the VAE decode moved to BF16, so their peak may be the old F32 decode. Looked at by eye: the edits keep the
source and hold still from frame to frame. Seen wrong: the bicycle's basket was left on the wall, one arm breaks up in the last frames
of the five-picture clip, and the swapped shirt came out closed over an undershirt the prompt asked to keep.

**API.** `POST /v1/native/video/stream` ran a 512x512 picture edit (98 s, loading included) and a 480x272, 17-frame video edit (66 s), 20
steps each, on the same card: every step and frame arrived as an event. An init image at 81 frames is refused with a 422 at planning.

**Range editing, 2026-12-24.** On an RTX 3060 12 GB, `IVideoService.EditAsync` resolved the 1.3B FP16 checkpoint through the
Wan 2.1 family and file metadata. The input was a one-second 256×144 test pattern at 16 fps with a black 128×128 reference
image. Seed 42, three steps, nine generated frames. Decoded frame hashes changed only at indices 4–11 for the half-open
0.25–0.75 s selection. This checks routing and assembly. Visual quality and the A14B pair were not tested for this feature.
`VideoRangeEditorTests` uses synthetic replacements to check presentation times, untouched frames and audio packet timing
on fixed-rate silent and variable-rate AAC fixtures.

**Tinted blocks on plain areas.** A 480x272 video edit shows faint tinted blocks on the snow in its last frames. The model makes them:
ByteDance's sampler with diffusers' VAE gives the same ones from the same inputs, and the engine's latent is 1.1e-2 from theirs after 20 steps
([parity](PARITY_VERIFICATION.md)). They get stronger with more steps and nearly vanish at 640x368.

**Speed against ByteDance's transformer** (BF16, torch 2.6.0 SDPA, same card, `dump_bernini.py bench`; ours is half a two-forward step):
2,550 tokens 0.5 s against 0.62 s; 15,840 tokens 4.6 s against 5.95 s; 33,390 tokens 14.2 s against 19.4 s.

**Decode.** The Wan 2.1 VAE takes 11.0 GB for an 848x480 clip in F32, whatever its length, and spills on a 12 GB card. Bernini-R decodes
in BF16: 5.2 GB, 3.8 s against 16.0 s for 9 frames, 61 dB against the F32 picture (`Wan21VaeDecodeDtypeTests`). `numerics.vaeF32=true`
brings F32 back. Plain Wan 2.1 still decodes in F32.

**A14B pair, RTX 4090 24 GB (Linux box), seed 42, fp8 files, `2bff88fab`, 2026-12-10** (job `bernini-r-pair-4090-gpu-jobs.md`). Step is the usual
one; the first step on an expert also loads it (92 s for the low-noise one). Peak is the whole card.

| Task | Size | Steps | Forwards per step | Step | Wall | Peak |
|---|---|---|---|---|---|---|
| Text to video | 848x480, 81 frames | 4 | 2 | 28.3 s high, 28.5 s low | 289 s | 24,056 MiB |
| Picture edit (delete a bicycle) | 848x848 | 40 | 2 | 2.2 s | 245 s | 18,257 MiB |
| Video edit (add a snowman) | 640x352, 33 frames | 40 | 2 | 8.0 s | 480 s | 20,570 MiB |
| Video edit with a reference picture | 352x640, 33 frames | 40 | 4 | 14.2 s | 729 s | 20,790 MiB |
| Text to video | 848x480, 81 frames | 40 | 2 | 28.9 s | 1,303 s | 24,067 MiB |

Every run exited cleanly with the active expert's 40 blocks on the card and none streamed. At 848x480 the card is full: the short run logged 320
`OOM on async first attempt` lines, the others fewer. Each is an allocation that failed once, most likely because CUDA's pool still held freed
buffers; the engine then waits for the card, returns the pool's free memory and asks again, and every retry succeeded. The cost looks small: the short run
logged 320 in 4 steps and the long one fewer in 40, and their steps differ by 2%. The peak is what the pool held, so it does not show how much
room the plan really leaves. Host memory was not read while the experts loaded. No claim about quality or parity: the clips await a look by eye.

**Not done:** comparing the released pair with ByteDance's code, putting one video into another on real weights, Vulkan, the reference's separate sentence for motion edits, its prompt
enhancer, and a SwarmUI class.

### PixVid

Catalog id `pixvid-t2v-1p3b-480p`, family `pixvid`. A Wan 2.1 transformer with 16x16 pixel patches and a convolutional head that predicts the
clean frames in OKLab; there is no VAE. The recipe reads the release's `config.json` beside the weights, so keep the two files together.
It refuses the 5B world model and the 14B 960p model by name. The 14B 480p model has the layout it accepts, but has not been run.

**Defaults:** 832x480, 21 frames (the longest clip the model was trained on) at 16 fps, 50 Euler steps, guidance 4, shift from the release's config.

**Real clip, RTX 3060 12 GB (Windows), CUDA, seed 42, 2026-12-16:** "A red fox runs through fresh snow at sunrise, cinematic lighting.", with
upstream's negative prompt. 2,271 s in all on a PC that also ran builds, median step 40.3 s, peak 12.0 GB on the whole card. Looked at by
eye: one fox, steady from frame to frame, runs through the snow with the sun behind the trees.

**Speed against upstream** (its PyTorch in BF16, same card, 21 frames at 832x480, two forwards a step):

| | Engine, CUDA | Upstream |
|---|---|---|
| Step after the first | 37.2 and 37.8 s | 39.8 s |
| First step | 75 s | 40 s |
| Blocks, per forward | about 14 s | 18.9 s |
| Pixel head, per forward | 5.8 s | 0.98 s |
| Peak on the card | 11.4 GB | 11.3 GB |

**Differs from upstream:** upstream rounds every sigma to BF16, and its first step then changes nothing. The engine keeps exact sigmas and an
F32 residual stream, so its first step counts. The text features come from the fp8 umT5-XXL of the Wan models; upstream uses the BF16 file, and the two
were not compared ([parity](PARITY_VERIFICATION.md)).

**Negative prompt:** without one the recipe uses upstream's own (Wan's Chinese list). `hartsy video` without `-n` sends the CLI's English text
instead.

**API.** `POST /v1/native/video/stream` ran a 480x272 clip of 5 frames and 8 steps on the same card, with upstream's negative prompt and with
none: every step and frame arrived as an event, and all frames equal the CLI's.

**Host memory:** up to 18.7 GB in the long clip. In a short run it peaked at 15 GB while the umT5 encoder loaded and ran, before sampling.

**Not done:** the 14B models, the world model, a SwarmUI class, preview pictures while it samples, AMD and Intel cards.
