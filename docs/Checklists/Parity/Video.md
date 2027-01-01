# Video generation and restoration

[Parity index and scope](../PARITY_VERIFICATION.md)

## MAGI-2 W4A8 expert decode

2026-12-29, CPU, PyTorch 2.6.0. [Pinned W4A8 checkpoint and tensor layouts](../../Research/MAGI_2_ARCHITECTURE.md#expert-storage).
Initial runs used ranges and an extract of layer 2. The final 31 focused tests passed with the
274,977,049,816-byte single-file checkpoint after its SHA-256 matched the pinned LFS digest.
Read-ahead decoded the final expert (head 15, local id 255) of every routed layer from 2 through 37.
All 72 BF16 projection digests matched independent PyTorch outputs. Other experts were not exhaustively checked.
The reference independently decodes the W4A8 grid with a dense 256-wide rotation. Both matrices of
head 15, expert 255 matched exactly (3,145,728 BF16 values), as did all 2,048 outputs for four saved
BF16 input rows from a CPU generator seeded with 42. Limits were 0.001 maximum absolute and 1e-4
relative L2 for weights, 0.025 and 0.01 for the expert and single head.

For the first two input rows, head 15 matched all 16 selections, including expert 134 on both rows.
Maximum combine weight error was 5.961e-8 (limit 1e-5). Seven of 1,024 combined outputs differed,
with maximum absolute error 0.015625 and relative L2 0.00057327.

### MAGI-2 complete feed-forward branch

Layer 2, one saved random BF16 token for each of the three modality groups. All 384 top-eight
selections across the 16 heads matched. Stage limits were 0.25 maximum absolute and 0.01 relative L2.
The sequential run and a run allowing 4 MiB for one decoded projection ahead returned identical
BF16 output bytes. This allowance excludes working tensors and transient decoder buffers.

| Stage | Maximum absolute | Relative L2 |
| --- | ---: | ---: |
| Pre-normalization | 0 | 0 |
| Split | 0.00390625 | 0.00002388 |
| Routed heads | 0.03125 | 0.00071298 |
| Merge | 0.0625 | 0.00144491 |
| Shared | 0.000003815 | 2.014e-8 |
| Modality-specific | 0.00390625 | 0.00002271 |
| Final BF16 sum | 0.125 | 0.00141124 |

Truncation gave 0.00405 relative L2 on the gate/up matrix. Nearest-even rounding reduced it to
1.674e-5. Rotating integer codes before applying the row scale eliminated that difference.
The first layer comparison still had 0.07669 relative L2 at the routed heads. One pre-normalized
BF16 value differed, switching head 11's last choice for the third row from expert 183 to 5.
NormModulate's wider CPU reduction restored the selection with the original limits.

Run [magi2_expert.py](../../../tests/python-reference/magi2_expert.py) and
[magi2_moe.py](../../../tests/python-reference/magi2_moe.py) with the checkpoint and a separate
fresh output path for each. Pass --all-layers to magi2_expert.py.
Set MAGI2_W4A8 to the checkpoint, MAGI2_REFERENCE and MAGI2_MOE_REFERENCE
to those outputs respectively, and HARTSY_REQUIRE_REAL_WEIGHTS=1. Run the diffusion test project
with filter FullyQualifiedName~Magi2. For the full transformer tests also provide the trace below.

### MAGI-2 W4A8 transformer

2026-12-29, CPU, PyTorch 2.6.0, [same checkpoint](../../Research/MAGI_2_ARCHITECTURE.md#expert-storage).
Run [magi2_transformer.py](../../../tests/python-reference/magi2_transformer.py) with the checkpoint
and a fresh output path, OMP_NUM_THREADS=3. Set MAGI2_TRANSFORMER_REFERENCE to that output.
Use the Release build. The independent PyTorch reference unpacks the checkpoint into BF16,
uses a dense rotation matrix and computes softmax and log-sum-exp without FlashAttention.
The last text up projection decodes to zeros. Its packed bytes are 0x33 with FP8 scale 1.

AllBlocksAndBothModalities processes one random token each in text, video, audio order with
seed 15, nontrivial spatial and time coordinates and supplied time features. It runs the input
adapters, 40 consecutive blocks with no residual resets and both output adapters. Native checkpoint
reads used C: and no mapped shards. Text and unused video channels were zero.

| Continuous pass | Relative L2 | Max absolute | Cosine |
| --- | ---: | ---: | ---: |
| Embedding | 0.00001309 | 0.001953 | >0.99999 |
| Largest intermediate difference, block 26 | 0.061706 | 6.25 | 0.99811 |
| Last residual | 0.044596 | 32 | 0.99902 |
| Video, 48 values | 0.037898 | 0.064364 | 0.99931 |
| Audio, 64 values | 0.022744 | 0.133117 | 0.99974 |

The initial 5% relative L2 check failed on 28 intermediate tensors, starting at block 21.
The first difference was in 21 of 73,728 BF16 embedding values. Applying the same PyTorch router
to both block 2 attention residuals changed one video selection in heads 2 and 3. A second
PyTorch run with four threads instead of three changed its own intermediate residuals by up to
4.93%, video by 2.54% and audio by 1.34%. Native versus that second run peaked at 6.49%,
with 4.41% video and 2.30% audio. The intermediate limit is now 7%, an empirical allowance for
accumulation through discrete routing on this fixture. The embedding limit remains 0.1%,
the last residual and predictions 5%, and the prediction absolute limit 0.25.

EachBlockFromReferenceInput started each block from the preceding PyTorch residual with room
for two whole experts in RAM and one projection ahead. All 80 attention and feed-forward
residuals passed the 1% relative L2 limit. The maximum was 0.58957% after block 35.
RoutingHeadMatchesReference compared the direct disk path with cold and warm passes using
12 MiB of host residency and a 6 MiB HostExpertCache standing in for the device. All BF16
output bytes matched and both caches had zero pinned experts after each pass.

On the RTX 3060, CudaBlocks replayed the 40 reference-fed blocks in 10 min 9 s. All 80
comparisons passed the same 1% limit. The maximum relative L2 was 0.70634% after block 29.
The original head-major attention call did not admit CUDA LSE. The shared sequence-length
attention call returns token-major output and head-major LSE, so only the small per-head
sink factors need transposition.

CudaContinuous with the parallel ConvRot decoder ran one uninterrupted forward in 3 min 9 s.
Relative L2 peaked at 5.89914% on block 37, with 4.50595% final residual, 4.20547% video and
2.16054% audio. Video and audio maximum absolute errors were 0.06843 and 0.13008. Limits
were unchanged. The sampled gate/up and down tensors for expert 255 in head 15 of all 36
routed blocks still matched all 72 PyTorch BF16 hashes. Replay and continuous timings cover
different expert placements and cannot isolate decoder speedup.

ThreeTiersMatchReference used a physical RTX 3060 and the single file on an NVMe SSD,
layer 2 head 15. Both passes selected the same 15 distinct experts as PyTorch.
One expert fit on CUDA, two in the host cache. The cold pass ran 16 pairs on the host.
The warm pass hit one GPU expert and one host cache entry, reading the rest through
the unmapped shard. Both passes measured 0.00057326 relative L2 and 0.015625 maximum
absolute error. No leases remained pinned. The OS can cache file reads.

Row-ranked admission served the repeated expert's two rows from one GPU slot. Repeating
the pair 16 times streamed 13 cold experts (78 MiB) through CUDA while retaining the same
one GPU and two RAM slots. Relative L2 was 0.00003355 and maximum absolute error 0.000977.

This checks one forward on prepared inputs. It excludes full CUDA denoising, unquantized weights, the prompt encoder,
the sampling loop, media decoding and generation quality.

### MAGI-2 packed reads

For dense routing on rotating disks, try `PackedReadAheadBytes = 128 << 20` with
`ExpertCacheRam = "128MiB"` and no VRAM cache. This reserves eight 16 MiB windows for nearby
packed rows across the interleaved gate, down and scale streams. The next request within a
window copies only its own rows. The remaining expert RAM budget backs decoded experts including
any VRAM admissions. Leave the option at zero for sparse routes, where overreading can cost more
than a seek. Compare physical reads and wall time at the same dimensions before tuning.

### MAGI-2 first-step timing

Set the five model variables below and `MAGI2_PROMPT_FILE` to the original single-prompt text file.
Run only `Magi2GenerationTests.ProfileFirstStep` with detailed console logging on an exclusive GPU.
It runs a 640×352, 102-frame request with seed 42 and six steps and cancels after the first step.
The existing stage profiler reports inclusive milliseconds for the transformer pass, attention and
MLP per layer, each routed head, expert projections and waiting for weights including decoding.
Nested times overlap. Synchronizing each scope changes throughput. Compare unprofiled generation
separately. Match the input file and memory policy across runs.

### MAGI-2 sampling recovery

Set `Magi2Request.CheckpointDirectory` to a dedicated local directory. The service replaces
`sampling.safetensors` after both Euler updates and before reporting each step. A subsequent
call with the same prompt, seed, dimensions, duration, step count and model files restores the
last completed step. A completed run can be decoded again without sampling. Set
`PreviewCheckpoint` to decode saved intermediate latents after stopping a run. A preview may
still contain noise. Only one call may use the directory at once.

The identity includes filenames, sizes, header hashes and modification times. Use trusted model
files, since this does not hash entire weight files. Cache budgets may change between attempts.
Use a new directory to force a fresh sample. Persistence defaults off.
Run `Magi2GenerationTests.ResumeClip` with the five model variables below to compare interrupted
and uninterrupted two-step sampling, including RGB frames and both PCM channels.

### MAGI-2 joint sampling

2026-12-29, noncommercial smoke checks on an RTX 3060 and the W4A8 checkpoint above. Set
MAGI2_W4A8 and the following file variables for Magi2GenerationTests in HartsyInference.Engine.Tests.

| Variable | File | Source revision |
| --- | --- | --- |
| MAGI2_TEXT | Qwen3.5-27B-Q4_K_M.gguf | [unsloth](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/3221f178a6b842d04f1fb42f1c413534adcc0a6a) |
| MAGI2_WAN | Wan2.2_VAE.pth | [Wan-AI](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e) |
| MAGI2_EAR | ear_vae_44k.pyt | [earlab](https://huggingface.co/earlab/EAR_VAE/tree/5950873f1bca6d105fb873af8b68f43b05380093) |
| MAGI2_STATS | audio_latent_stats.safetensors | [sand-ai](https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c) |

The staged test used prompt Rain, seed 42, one step, 32×32 and 0.24 seconds. Set MAGI2_ARTIFACTS
to an output directory. EncodeText returned three 5120-wide rows from layer 61. Set MAGI2_FEATURES
to text.safetensors in that directory for Sample. A CPU step through 40 blocks with 128 MiB of host
expert cache took 21 min 34 s. Set MAGI2_CLIP to the same directory and MAGI2_FFMPEG to the
encoder executable for DecodeMedia. Without MAGI2_CLIP the decoder test uses zero latents.

Wan returned five distinct frames before the repeated sixth. The EAR WAV held 10,584 samples per
channel at 44.1 kHz. An independent PyTorch F32 decode of those audio latents compared with
the PCM16 WAV gave 0.002822 relative L2 and 0.00001570 max absolute error. This includes PCM
rounding. The one-call GenerateClip check also passed at 16×16 for two frames and 3,528 samples
per channel in 16 min 47 s before the shared packing and attention refactor.

ReusesExpertsBetweenSteps used the saved Rain features, seed 42, one video token and four audio
tokens over two steps. The shared scheduler admitted 32 CUDA experts and 128 host experts
(192 MiB and 768 MiB). Step one ran all 36,864 routed rows on the host. Step two served
27 rows from 19 CUDA cache hits and recorded 71 additional host hits. The other 36,837 rows
ran on CPU, including cold positional reads. No shard was mapped or expert left pinned after
either step. Elapsed time was 10 min 5 s. Host hits include the first acquisition of a newly
loaded weight. Expert hits and routed rows count different things.

With row-ranked admission on the same two-step input and budgets, step two served 45 rows
from 24 CUDA hits and recorded 66 additional host hits. Both pools stayed within budget with
no pins at either step boundary. Elapsed time was 17 min 20 s. The GPU served more rows
but total expert hits were unchanged and this run was slower.

These small runs check execution and timing. They do not establish quality, full-resolution performance,
text parity with upstream W4A8, or a GPU speedup. A single step does not exercise warm expert reuse.
See ThreeTiersMatchReference above for measured CUDA hits.

### MAGI-2 720p smoke test

2026-12-29, RTX 3060 12 GiB, Release. Generate720p used the same five files as the joint sampling
test above. Set MAGI2_FFMPEG to the executable and MAGI2_CLIP to a fresh output directory.
The engine encoded Rain, sampled one step with seed 42 at 1280×720 and 25 fps, decoded
both latents and wrote an MP4 in 56 min 43 s. This run used no persistent expert cache.
The two-step cache test above uses smaller inputs.

FFprobe reported six H.264 frames, stereo AAC at 44.1 kHz, and 0.240 s on both streams.
The WAV had 10,584 samples per channel. Five PNGs had distinct hashes and the last frame
repeated the fifth. FFmpeg decoded both streams with no errors. The first frame showed
a repeating texture. A single step cannot establish prompt fidelity or quality at 16 steps.

Total device usage peaked at 4,910 MiB in ten-second samples, including other desktop use.
The process peak working set was 26,030 MiB. Process reads reached about 218 GB before
audio decoding. These figures include setup and filesystem caching. They are not per-model
allocation limits or physical disk bandwidth.

### MAGI-2 Wan CUDA decoding

On the same RTX 3060, WanCudaMatchesHost used the real Wan checkpoint and identical seeded
latents at 32×32. The largest per-frame mean absolute RGB difference against CPU was 0.819
on a 0–255 scale (limit 5). WanCuda720p decoded six 1280×720 frames including the repeated
tail in 25 s. The 720p check used noise latents and checked dimensions and variation only.

### MAGI-2 full 16-step schedule at 720p

On December 29–30, 2026, FullSchedule720p passed on the RTX 3060 in 7 h 40 min. It used
the same files, Rain prompt, seed and output settings as Generate720p, including the
Qwen3.5-27B Q4_K_M GGUF. The service reported steps 1 through 16 in order with 3 GiB
each for the RAM and CUDA expert caches. Wan ran on CUDA and EAR on CPU.

FFmpeg decoded the MP4 without errors. Both streams lasted 0.240 s. FFprobe reported
six H.264 frames at 1280×720 and 25 fps, and stereo AAC at 44.1 kHz. The WAV contained
10,584 samples per channel. The first five PNG hashes differed and the sixth matched the
fifth. The first frame showed a kitchen with a rain pattern across the image. This short
test does not establish long-clip consistency, audio fidelity or upstream prompt parity.

Ten-second samples of total device usage peaked at 12,090 MiB including other desktop use.
The process peak working set was 22,813 MiB. During step nine CUDA reported no free memory
after a successful allocation. Windows may have backed allocations with system memory.
The cache budgets bound expert storage only. Treat them as test settings, not recommended
defaults for 12 GiB devices.

### MAGI-2 longer clips and performance

December 30, 2026, RTX 3060 12 GiB and i7-9700K, Release. Generate720p alternated the
six-frame implementation at a137c7d4e with e58ce4eff. Same files, Rain, seed 42, one
step and no persistent expert cache. Both pairs produced identical PNG and WAV bytes.
Whole-device usage sampled every five seconds includes desktop use and can miss peaks.

| Run | Elapsed | Peak GPU MiB | CUDA memory warning |
|---|---:|---:|---|
| Baseline 1 | 35m 49s | 12,092 | Yes |
| Revised 1 | 19m 58s | 7,246 | No |
| Baseline 2 | 24m 26s | 11,917 | Yes |
| Revised 2 | 18m 37s | 7,694 | No |

The revised runs averaged 36% less wall time. These timings include text encoding, sampling,
decoding and muxing. They do not isolate expert cache performance. ThreeTiersMatchReference
separately checked immediate admission on a cold 32-row batch with one slot in each tier.
The admitted expert served 32 routed rows and the other 224 streamed through CUDA. No
leases stayed pinned. Relative L2 versus the repeated reference was 0.00003355.
WanCudaMatchesHost on three latent groups peaked at 0.804 mean absolute RGB difference per
frame on the 0–255 scale. The 72 sampled expert projection hashes still matched PyTorch.

Longer tests used the same checkpoints and seed with 1 GiB per expert pool. A single
18-frame attention call exceeded the CUDA partial-state limit. Query tiling kept full
key and value context. QueryTilesPreserveFullAttentionAndSinkMass matched CPU output
and log-sum-exp exactly, including a single-row tail.

| Test | Steps | Frames | Seconds | Samples per channel | Elapsed | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|---:|
| LongerSmoke720p | 1 | 18 | 0.72 | 31,752 | 28m 04s | 10,158 |
| LongerSchedule720p | 16 | 10 | 0.40 | 17,640 | 5h 41m | 11,866 |

FFmpeg decoded both MP4s without errors. Each had matching H.264 and stereo AAC durations,
25 fps and 44.1 kHz. Only the final PNG repeated. The 16-step first frame showed rain over
water and trees. CUDA warned about memory pressure during step five. The 18-frame run
checks shape and transport only. Neither run establishes multi-second video or audio quality.

## PixRenderer streaming

partial

2026-12-28. [Checkpoint and protocol](../../Research/PIXRENDERER_ARCHITECTURE.md). RTX 3060, 13 frames, seed 42. CUDA noise max absolute difference 2.39e-6. Prompt encoding cosine 0.999796 over 22 × 4096, first velocity cosine 0.999994 on identical hidden states.

Small F32 CPU inputs against the publisher with trained weights gave encoder errors below 7e-6 and pixel readout below 8e-7. These component checks do not establish pixel parity for a generated clip.

## Loxi-Edit

partial

2026-12-26. [Pinned artifacts and service](../../Research/LOXI_EDIT_ARCHITECTURE.md). GRID s1 bbaf2n with the official half portrait, four steps, RTX 3060. Replayed saved RGB and seed-43 noise against upstream 94e91ee5 with eager RoPE, SDPA, BF16 experts, F32 time projections and ordinary Wan2.1 VAE.

RGB24 MAE over nine frames 1.196 at 144×256 and 0.723 at 256×448. Across 45 frames including cache rollover at 256×448 MAE 0.834, PSNR 43.00 dB. C# pipeline 57.22 s excluding load. Separate service test on encoded input emitted two byte-identical nine-frame clips after first-frame cancellation.

No live, FP8, TensorRT or identity claim.

## MiniMax-H3

(dense/base plus 2026-08-29 expansion) ⚠️ mixed

**Original dense/base path:** real-weight video plus stereo-audio generation confirmed 2026-08-03 on RTX 3060; FL2VA, Ref2VA, reference-video/audio conditioning, LoRA, and the int8 ConvRot **DiT** have subsequent real-weight adherence/load coverage recorded in `MODEL_STATUS_VIDEO.md`.

This is e2e evidence, not a whole-DiT numerical layer diff. **Dense guide/mask implementation:** an exact-hash, operator-provided FL2VA internal canary passed 2026-08-30 on RTX 4090 with a frame-17 visual guide plus continuous video/audio denoise masks.

Two 512x288x39, 30-step generations were directly inspected as coherent; final-tree guide SSIM was 0.82688, preserved-region SSIM 0.86641 versus generated-region 0.61862, and post-onset audio RMS 0.02117. `MiniMaxH3GuideMaskRealWeightTests` first asserts the public release block, then uses a friend-test-only binding unavailable to shipped callers; it persists exact artifact/output hashes and execution summaries.

**Remaining expansion boundary:** the public guide/mask surface, Turbo/Hybrid linked profiles, PDD head fusion, Fun ControlNet, and the int8 ConvRot **video VAE** still lack their complete surface, canary, numerical, performance/memory, and live Swarm gates. Those remaining profiles stay gated.

**VSA ComfySol64V1 was subsequently released (2026-08-31)** with exact-checkpoint real-weight and live Swarm evidence; other VSA profiles remain gated. See [video status](../MODEL_STATUS_VIDEO.md) for the precise release boundary.

## H3 orbit preset

(`hartsy video --preset h3-splat-orbit`, ring 1 of tazmannner/H3-Image-to-Splat) 🔬 run only, no reference comparison

RTX 4090 on the GPU box, CUDA, 2026-12-09, engine `a05e673f8` (PR #1720 merged with #1722): `minimax_h3_fl2va_pruned_fp8_scaled.safetensors` (sha256 `12944c1f…`), `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`, the fp16 video VAE, BiRefNet-matting; one generated full-body character, seed 42, **124 frames at 992x992, 20 steps**, CFG 1, shift 12/3.

The DiT streamed (6.8 GB short of resident), 241.5 s per step, peak 15.6 GB, wall 1:56:10 with 123 mattes. Five frames (1/31/62/93/124) checked by eye: the camera circles the subject, same character, last frame matches the first, clean mattes.

Nothing compared with ComfyUI; the void still, schedule and canvas differ from upstream by design ([H3_IMAGE_TO_SPLAT.md](../../Research/H3_IMAGE_TO_SPLAT.md)).

## SeedVR2-7B (v1 NaDiT)

✅ (DiT)

**v1 architecture parity 2026-08-02.** The 7B's `models/dit` tree differs from the 3B's `dit_v2` in exactly four ways (pixel-basis rope `linspace(1,128,10)·π` / 60-of-128 dims / `linspace(−1,1)` per-window positions / video-only; plain GELU-tanh MLP; all-36-blocks split; no tail norm or last-layer text shortcut).

Tiny-config dump against ByteDance's `models.dit.nadit` (`Parity/seedvr2_transformer_v1_parity_dump.py`, SDPA shim): **blocks ≤9.1e-4, output relL2 8.96e-4** (`Dit_TinyConfigV1_ForwardMatchesReference_PerBlock`, first-divergence bisection). `SeedVr2Config.Detect` flags the plain-MLP+no-tail signature as v1 (`PixelRope`) instead of throwing; window partition / preprocessing / VAE are shared with the 3B chain below.

## SeedVR2-3B (restoration)

✅ **Every stage gated before the next was built (2026-08-01).** Window partition EXACT (2,490 slices incl. ragged/shifted, committed fixture — Unit tier); preprocess maxAbs 2.3e-6 vs ByteDance's own transforms; VAE encoder mean/logvar relL2 2.9e-6/6.5e-7 + decoder 2.6e-6 vs REAL `ema_vae.pth` (`dump_seedvr2_vae_reference.py`); tiny-config NaDiT 4-block trace ≤8.9e-4, output relL2 1.05e-4 with first-divergence bisection (`SeedVr2Tests` + `Parity/seedvr2_transformer_parity_dump.py`); **full-pipeline E2E vs Python real weights: SSIM 0.99950 / 56.6 dB** on the 9-frame BBB clip, Python noises injected (`SeedVr2Tests`).

Reference oddities verified by probe and ported as-trained: tail `vid_out_ada` cache-key collision (attn slice), last-layer `vid_only` scope, txt self-residual doubling.

## Bernini-R 1.3B (Wan 2.1 backbone, in-context tokens)

✅ (DiT forward)

**2026-12-10, `wan2.1_bernini_1.3B_fp16.safetensors` (sha256 `80fa7848`), against ByteDance's `WanTransformer3DModel` @ `e6c2cf11` (F32, torch 2.6.0 CPU, diffusers 0.35.1, `dump_bernini.py real`).** One forward with a 3x16x24 target, a source video and a reference picture of another size, at timestep 694, random inputs: relative RMS of the hidden state after each of the 30 blocks and of the velocity.

CPU F32: worst block 2.9e-6, velocity 9.1e-7. CUDA (RTX 3060): worst block 1.7e-3, velocity 4.9e-4 (`BerniniRealWeightTests`). The text encoder and VAE are the Wan family's and were not compared again. Generated clips were judged by eye only.

## Bernini-R 1.3B, whole video edit

✅ (sampler and decode, one edit)

**2026-12-10, RTX 3060, the same weights and reference code, `dump_bernini.py trajectory` and `BerniniTrajectoryTests`.** 480x272, 17 frames, 20 steps of 2 forwards with projected guidance, from the same noise, umT5 features and source frames.

Relative RMS: source latent 2.9e-3 (engine encoder against diffusers'), final latent 1.14e-2, per latent frame 8.0e-3 to 1.7e-2. The reference's latent through the engine's BF16 decode against diffusers' F32 decode: 51.3 dB.

The reference's frames show the same tinted blocks on plain snow in the last frames, so the model makes them at this size. Not compared: 40 steps, the full 848x480 size, the A14B pair.

The four Bernini CUDA tests were run again on `2bff88fab`, after the CUDA attention change of #1706: this edit 1.14e-2, the block comparison above 1.71e-3 at worst and 4.94e-4 for the velocity, the tiny pair 5.03e-3 with the same bits streamed and resident, the BF16 decode 61.1 dB.

## PixVid 1.3B 480p

(Roblox, pixel-space Wan DiT with a convolutional head) ✅ (transformer forward and sampler; the fp8 text encoder was not compared)

**2026-12-16, `t2v-1p3b-480p` (sha256 `1ebc26d6…0cba0`) against unchanged Roblox/PixVid @ `478cfe80` (F32, CPU, `dump_pixvid.py real`).** One forward at each of the timesteps 999, 400 and 20, 3 frames at 96x128, random text features: relative RMS of 45 stages (embeddings, 30 blocks, every head stage, x0 with and without the stage dumps, velocity through `X0FlowPredictor`; `PixVidRealWeightParityTests`).

CPU F32: worst stage 7.0e-6, velocity 3.9e-6 at most. RTX 3060 in default arithmetic (some products and the attention in F16 or TF32): CUDA worst stage 6.4e-3, velocity 3.3e-4 / 2.1e-3 / 2.3e-3; Vulkan 2.6e-3, velocity 1.4e-4 / 6.8e-4 / 9.9e-4. Upstream's own BF16 run against its F32 run: velocity 3.4e-3 / 1.3e-2 / 3.4e-2.

**Tiny model** (random weights, 4 frames, one timestep and one per frame, head whole and in chunks of 1 and 3; `PixVidParityTests`, `PixVidGpuParityTests`): in F32 the worst stage on CUDA and Vulkan is 3.9e-6 (the time embedding; blocks and head 2.6e-6); in default arithmetic 1.7e-3 on CUDA and 3.7e-4 on Vulkan.

**Sampler, tiny model** (`PixVidSamplingParityTests`, `PixVidSamplingGpuTests`: guidance, gamut clamp and whole timesteps, F32 on both sides): final clip 1.6e-5 and 1.2e-5 on CUDA, 1.9e-5 and 1.6e-5 on Vulkan, in two runs, the second one below the sigma floor.

**All 50 steps on the released weights** (`PixVidRealSamplingTests`, RTX 3060, 5 frames at 96x160, the same umT5 features and noise on both sides), distance from upstream's F32 run after steps 1 / 10 / 30 / 50: CUDA 2.2e-4 / 3.4e-3 / 3.3e-2 / 4.1e-1, Vulkan 3.5e-5 / 7.3e-4 / 8.1e-3 / 1.5e-1, upstream's own BF16 run 4.0e-3 / 1.7e-2 / 8.4e-2 / 6.3e-1.

The schedule amplifies rounding, so the final clips differ in places (largest RGB difference 252 on CUDA, 213 on Vulkan); the test asks that ours stays closer to upstream's F32 than its BF16 does. Token ids equal upstream's, also at the 512 limit and for the default negative prompt.

Not compared: the fp8 umT5 file against upstream's BF16 encoder, a clip at 832x480, the 14B and 5B models.

## Bernini-R sampler and guidance (tiny config)

✅ (tiny config only)

**2026-12-10, CPU F32 on both sides, random two-layer experts in BF16, same reference (`dump_bernini.py tiny`, `BerniniParityTests`).** The final latent of the reference's own `sample` after 6 steps from its noise: text, video edit, two and six reference pictures, video edit with pictures, picture edit, and both chained modes across the switch of experts at timestep 875.

Relative RMS 1.05e-6 to 1.23e-6. The 40-step sigma grid and integer timesteps are equal; source sizes, sampled frames and prompt sentences are equal (`BerniniRecipeTests`). On CUDA the pair gives 5.0e-3, and streaming its blocks gives the resident run's exact bits. The released A14B pair has no numerical comparison yet.

## Bernini-R selection in SwarmUI

🔬 (integration only)

2026-12-24, RTX 3060 12 GB, [backend #72](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend/pull/72) with alpha.502. A 40-step 1.3B render and a three-step A14B render changed only frames 4–11 of 16. Both preserved every AAC byte. See [fixture and limits](../../Research/BERNINI_R_ARCHITECTURE.md#swarm-selection-check).

## Wan T2V-14B (backbone)

✅ **Python layer-diff vs `comfy/ldm/wan/model.py` (fp8-dequant weights, 2026-07-01):** patch_embed exact, all 40 blocks ~1e-3 teacher-forced, autoregressive output relL2 4e-3 = fp8 noise floor. De-risks the shared Wan transformer/attention/RoPE/fp8 stack for the whole family. See memory `wan-14b-fp8-divergence`.

## MiniMax-H3 FL2VA Q2_K GGUF (unsloth) decode against gguf-py

✅ CPU codec only; weights, no generation

**2026-12-16, CPU, branch `fix/h3-q2k-check` off `6988d7a32`; `unsloth/MiniMax-H3-GGUF` revision `babc040e`, `minimax_h3_fl2va_pruned-Q2_K.gguf` (6,724,190,304 bytes, LFS sha256 `696866a3…`; header: 532 tensors, 212 BF16 + 102 F16 + 10 F32 + 208 Q2_K, as in the 2026-09-18 run).** All eight Q2_K weights of blocks 0 and 25 (770.7M values) fetched by HTTP range and decoded by gguf-py 0.17.1 `gguf.quants.dequantize` in a throwaway container: our `GgufDequantizer` F32 decode equals it bit for bit on every value, and the BF16 decode equals its round-to-nearest-even on every value.

Bound set before the run: bit-identical. Also equal on 4,096 random blocks with finite scales, including zero, F16-subnormal and ±60000 scales (gguf-py has no Q2_K quantizer).

The same eight weights against the Q4_K sibling's (gguf-py decode): relative RMS 0.277 to 0.291, cosine 0.957 to 0.962, RMS within 1%. `GgufQ2KReferenceParityTests` pins two real and five edge blocks.

Not covered: the CUDA dequant kernel (index map checked by reading against ggml's `dequantize_row_q2_K`; `GgufCudaDequantReferenceTests` written, not run), the fused Q2_K GEMV kernels, the other 48 blocks and the token refiner, and the box copy's own sha256 (the repo history was squashed on 2026-10-16).

## Wan family e2e (TI2V-5B, T2V-1.3B/14B, I2V-14B, A14B MoE ×2, FLF2V, VACE-1.3B)

✅(e2e)

Real-weight coherent output on the 4090 (2026-07-01/02) via `WanVariant_Gpu_E2E`/`WanVace_Gpu_E2E`/`WanLoader_Gpu_E2E`; fp8 CFG-renorm + MoE expert swap productionized (`WanVideoLoader`).

The expert swap regressed when the DTO refactor (`a688dc4`) deleted the extension loader; restored 2026-08-07 through the native contract (`VideoRequest.VideoSwapModel`/`VideoSwapPercent` → `WanVideoRecipe.ConstructBase` second-DiT load + `ResolveBoundary` flow-shift warp, boundary math pinned by `WanExpertSwapTests`) — the native path itself has no real-weight e2e yet (no A14B pair on the dev box).

Per-variant numeric layer-diffs (beyond the 14B backbone) pending.

## HunyuanVideo 13B (T2V)

✅ **DiT parity-verified vs diffusers `HunyuanVideoTransformer3DModel`** (per-stage relL2: projin 7.6e-8, refiner 1.3e-7, double0 6.9e-7, single0 1.0e-6, velocity 2.7e-6; ~~HunyuanVideoDitParityTests~~, dumps via `Parity/hunyuan_video_transformer_parity_dump.py`) — held through the GPU-RoPE + fp8-native migrations.

**VAE decode: internally cross-verified** (batched replicate-pad CausalConv3d corr=1.000000 / maxAbs 7e-5 vs the per-frame host reference on the real checkpoint, `HunyuanVideo_Gpu_VaeDecode_BatchedMatchesPerFrame`; tiled-vs-untiled corr 0.9997) but **no Python reference dump yet** — visual-only vs upstream, the remaining parity gap.

E2e coherent at 2.15 s/step (fp8-resident + `numerics.fp8Native=true`), quality clean vs the F16-fallback baseline (~1% mean px noise, no DC bias — embedded guidance, no CFG).

**CLI catalog-path re-verified 2026-07-21** (`HunyuanVideoRecipe`, `hartsy video -m hunyuan-video`, bf16 checkpoint + BF16→F16 cast) — coherent, prompt-faithful cat-in-grass clip on the first attempt, no bug found.

## Kandinsky-5.0 T2V Lite (2B)

✅(e2e)

Real-weight coherent prompt-faithful output on the 4090 (2026-07-02, first attempt) — `Kandinsky5_Gpu_T2V_ShortClip`, 25f 512×512 cfg 5.0, pre-computed Qwen2.5-VL/CLIP-L embeddings. VAE = the parity-tracked HunyuanVideo decoder (see its row).

Numeric layer-diff vs the diffusers `Kandinsky5Transformer3DModel` pending; T2I backbone shares the transformer classes.

**Live Qwen2.5-VL/CLIP-L text encoding shipped + CLI catalog-path re-verified 2026-07-21** (`Kandinsky5VideoRecipe`, `hartsy video -m kandinsky5-video`) — coherent on the first attempt with the new live-encode path too.

## LTX-Video / LTX-2 / WanAnimate / WanS2V / Lance-video

⚠️ mixed

See [video status](../MODEL_STATUS_VIDEO.md) for per-checkpoint generation and numerical coverage. LTX-Video/Lance CLI generation was verified July 21. The July 21 split LTX-2.3 checkpoint run produced checkerboard/noise with exploding VAE up-stage activations (±33→±943); this is historical failed evidence, not a current rerun.

Later VAE layer-diff work corrected spurious upsampler residuals and padding ([reference procedure](../../../benchmarks/ltx2_conv_layerdiff/README.md)); rerun the exact split checkpoint before marking that failure resolved.
