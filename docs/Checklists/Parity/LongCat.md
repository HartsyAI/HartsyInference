# LongCat video, Avatar and block-sparse attention

[Parity index and scope](../PARITY_VERIFICATION.md)

## LongCat-Video base DiT (tiny config, B1)

✅ (tiny config only)

Engine commit `766b7ee45` (B1, #1081; ancestor of main). **2026-11-24, CPU F32, tiny random model (2 blocks, hidden 128, 4 heads of 32), pinned reference meituan-longcat/LongCat-Video @ 58eb336 run with flash-attn replaced by torch SDPA (torch 2.15.0 CPU in the hartsy-ref:cpu image, diffusers stubbed to its config base classes), `tests/python-reference/longcat_dit` + `LongCatDitReferenceParityTests`.** Six scenarios (t2v, i2v, vc, avatar reference + skip window, skip-window fallback, avatar i2v), 270 stage comparisons, 0 over limit, max relRMS 5.8e-7 against a 1e-5 limit (RoPE tables 1e-6): t_freq, patch/timestep/caption embeds, RoPE tables, and per block modulation, attention input, self-attention with the conditioning masks, text cross-attention, SwiGLU FFN and block output, block 0 q/k/v, final layer and velocity; compared cumulatively and per block on the reference's own inputs.

No real weights, no GPU, no INT8/LoRA; the avatar audio path is a later phase.

## LongCat-Video base pipelines (tiny config, B4)

✅ (tiny config only)

Engine commit `c3af1e60b` (B4, #1111; ancestor of main). **2026-11-24, CPU F32, the same tiny checkpoint, pinned reference @ 58eb336 run in the `hartsy-ref:cpu` image.** `tests/python-reference/longcat_pipeline` drives the reference's own `LongCatVideoPipeline` loops (t2v, distilled t2v, i2v, `generate_vc` with its default KV cache and `enhance_hf`, and a two-segment chain) with its own scheduler and CFG; stubs are the diffusers/transformers base classes, ftfy, loguru, the VAE and umT5 (replaced by latent seams). `LongCatPipelineParityTests`: sigma and timestep lists, and per-step guided velocity, stepped latents and final latents, 0 over a 1e-5 limit; max relRMS 1.4e-6 across all scenarios.

Not verified: the Wan VAE and umT5 numerics (real weights), the shipped scheduler shift (the pinned repo does not ship it; the dump uses shift 3), any GPU or real-weight run.

The reference's no-cache branch of `generate_vc` differs from its default cached path (its CFG scale covers the discarded conditioning frames), and the port matches the cached path only.

## LongCat-Video 720p refinement (tiny config, K4)

✅ (tiny config only; CPU and CUDA)

**2026-11-27, engine `3f811e0e7` with the dumper of `9c81e1d36`, RTX 3060 12 GB (Windows, driver 610.88).** `generate_refine` of meituan-longcat/LongCat-Video @ `58eb336` with its DiT, scheduler and own Triton block-sparse kernel (`dump_longcat_refine.py --triton`, `lc-ref-bsa:cu124`, the DiT in F32 on the CPU, the attention on the card), on the tiny B1 checkpoint with the released 4x4x4 blocks at sparsity 0.5 on an 8x12 token grid, with an image condition (4 conditioning latents; the conditioning attention reads 3 of 6 key blocks, the noisy one 6 of 12) and without one (3 of 6), shift 12, five steps. `LongCatRefinementParityTests`, 2 passed: sigmas and timesteps identical; velocities relative RMS at most 3.1e-7 on the CPU and 3.3e-7 on CUDA (exact F32 GEMMs); stepped and final latents at most 1.2e-7 (bound 1e-5).

A CPU-only dump with the reference's own block selection and torch dense attention over the selected blocks matches to figures of the same size, and fails at 1.7e-2 or more when run dense.

**Not covered:** pixel preparation, the VAE, the refinement LoRA (its merged-weight equality is `LongCatLoraTests`), BF16, Vulkan, real weights.

## LongCat-Video base through SwarmUI (real weights, RTX 3060 on the GPU server; a run, not a parity check)

🔬 run only, no reference comparison

2026-11-27, request at 12:34 server time, on the GPU server's RTX 3060 (not this PC's card; not the live SwarmUI instance). SwarmUI extension head `884d889b7`, merged as `b5d680a6e`, built against engine `c2526b65e`. A missing `config.json` is refused by name in 2 s.

Generation: 480x272, 17 frames, 15 fps, 10 steps, seed 1234, prompt "a lighthouse on a cliff at dusk, waves breaking below, slow camera move". HTTP 200 in 875 s (735 s to ready). GPU peak 8257 MiB. Frames 0, 8 and 16 coherent on visual check. Limits seen: two soft smudges, at frame 0 only; little camera motion.

Not captured: the engine version line and per-step times.

## LongCat `numerics.tileFromDevice` (attention tile and gates from device VRAM; default off)

🔬 A/B and lanes run on the RTX 4090; the knob stays off by default. At 640x368 the knob differs more than main's run-to-run spread; default-on not decided

**2026-11-26, RTX 4090, 93 frames, seed 1234, real LongCat-Video-Avatar 1.5 weights (INT8 base, `lora/dmd_lora`), commit `403637597` (#1286, merged as `63ba6e784`).** Knob off (main) and on, two runs each at 640x368 and 832x480.

**Two runs per knob setting at `403637597`, byte-identical within each setting, no OOM at either size:** knob output at 640x368 sha `ec0e47b3`, at 832x480 sha `6182eb4a` (the same as the earlier `c3a55333c` knob output).

Wall time, main against knob: 640x368 366 s against 364 s and 290 s; 832x480 774 s against 816 s and 907 s (several steps overlapped other GPU jobs and builds, so wall times are not a clean comparison).

Peak reserved memory: 640x368 19,922 MiB main against 20,694 and 20,239 MiB knob; 832x480 20,156 MiB against 19,902 and 19,866 MiB. Median step: 640x368 31.3 s main against 31.0 and 30.9 s knob; 832x480 91.4 s against 92.6 and 95.7 s.

Frame MAD/PSNR at frames 0, 46 and 92, main against knob: 640x368 1.00/43.2, 8.43/21.1, 11.65/19.1; 832x480 0.77/45.2, 1.55/38.7, 2.27/35.4. The 832x480 knob-vs-main pair sits inside the spread of an earlier main-vs-main pair (0.77/45.2, 1.48/39.7, 3.34/30.3).

**640x368 knob-vs-main differs more than main's spread; no visible artifacts in the two frames checked; cause not established.** Three more main runs (`54927c6c6`, which is **not** an ancestor of `403637597`: merge-base `93f46b21e`; shas `9a8017d8`, `26e7f48c`, `4b01f71f`; 366, 360 and 331 s).

The `src` differences between `403637597` and `54927c6c6` outside the knob files are KimVocal2Network, FxService, FastFrames, MovieRoll, HunyuanImage and HunyuanVideo15, Duo, CrossFrameKvRing and a BlockStreamingScope change that frees weights (#1267; weight residency, not attention numerics); none is a LongCat or attention numerics file.

The three main runs differ among themselves by PSNR 23.9 to 30.2 dB at frame 46 and 22.5 to 26.6 dB at frame 92. The knob output (sha `ec0e47b3`, identical in two runs) against each main run: frame 46 21.05, 20.87 and 19.37 dB; frame 92 19.13, 20.06 and 19.33 dB. Every knob pair is at least 1.5 dB below every main pair.

Frame 0 is about 43 dB for all pairs. Visual check of frames 46 and 92 (main 2 against knob): same character and identity, small pose and hair differences, sharpness not judged. Evidence on the server at `/home/hartsy/evidence/longcat-640-noise-O/`. The earlier baseline pair is `ed0e12a09`: 1.0/43.0, 6.2/23.7, 9.2/20.5.

Tile log (`tileFromDevice` lines): 640x368 calls 384, halved 0, over 0, tile rows 379; 832x480 tile rows 224; free VRAM low points 3.4 to 3.8 GB at 640x368 and 4.2 GB at 832x480.

**Lanes (JOB H, same card and commit): 12 runs, return code 0, no failures with the knob off or on; 52 skipped for environment or assets, 15 more print SKIPPED and return, none in LongCat.** `HARTSY_LONGCAT_CUDA_PARITY` was not set in those runs, so the four `LongCatCudaParityTests` facts skipped there; their 4/4 CUDA pass is the earlier 3060 run (`8326f0856`), not this one.

Not measured here: the per-frame images; sharpness. **Tile-path GPU run (JOB P, 3060, at `bffab770e`, date not given):** two runs, 8/8 each, 0 skipped, about 46 s, peak 451 MiB; `SdpaTiledGpuTests` 4 rows ran on CUDA both times.

Log: `row=tiled.f32 executed=4`, `calls=4 halved=0 totalMiB=11911 freeMiB 11460-11462 tileRows=[1,37,512,1537]`, no gate lines (forced-tile path only; the gate path is not exercised on GPU). Evidence `/home/hartsy/evidence/longcat-tile-followup-bffab770e/`.

## LongCat-Video and Avatar device paths (tiny config, synthetic weights)

✅ (tiny config, CUDA and CPU)

**2026-11-26, RTX 3060 (GPU server), commit `8326f0856`, 0 failed, 0 skipped.** CUDA: `LongCatCudaParityTests` 4/4 (video and avatar cached loops in two lanes: exact-GEMM bound 1e-5, default TF32 bound 1e-2) and `LongCatDeviceResidencyGpuTests` 2/2 (read-count budget, no tolerance).

CPU (`CpuBackend`, not CUDA): `LongCatVideoDeviceLoopTests` 5/5 and `LongCatAvatarDeviceDenoiseTests` 4/4, device against host loop within 1e-5.

Measured worst diffs for the 3060 are in the server run log (`/home/hartsy/evidence/longcat-8326f0856/`) and not copied here; the 4090 values for the same test are 2.384e-6 and 1.188e-6 exact, 2.961e-3 and 1.633e-3 TF32. Status row: [MODEL_STATUS_VIDEO.md](../MODEL_STATUS_VIDEO.md).

## LongCat-Video-Avatar DiT, audio modules and denoise loops (tiny config)

✅ (tiny config only)

Engine `main` `d19ade0f6`. **2026-11-27, CPU F32, tiny random models, 8 of 8 passed, 0 skipped.** Reference meituan-longcat/LongCat-Video @ `58eb336` (fetched fresh) in the `hartsy-ref:cpu` image (torch 2.15.0, numpy 2.5.5, CPU), dumpers `tests/python-reference/longcat_avatar` (flash-attn replaced by torch SDPA, diffusers stubbed).

Audio projection and audio cross-attention (text- and image-to-video), the DiT's at2v, ai2v and avc calls, and the at2v, ai2v and cached and uncached avc loops: relRMS at most 1e-5; the KV cache's block 0 and 1 keys and values: at most 1e-6; sigma schedules: at most 1e-6 absolute.

The tests assert these bounds and print no figures. The loop reference transcribes the pinned pipeline's loops around the pinned model's forward; it does not run the pipeline class. The two-segment chain fact checks finite frames only, so no chain parity is claimed. No real weights.

## LongCat-Video-Avatar release LoRAs (tiny config)

✅ (tiny config, CPU F32)

**2026-11-27, CPU F32, 6 of 6 states passed: engine `main` `b72795dbb` plus the change that added this row; reference `meituan-longcat/LongCat-Video` @ `58eb336`, torch 2.15.0+cu132 on the CPU, safetensors 0.8.0, offline container.** `LongCatAvatarLoraParityTests` against `dump_longcat_avatar_lora.py`: two LoRA files written from the reference's own `LoRANetwork` on the seven linears of each block (rank 4, every weight random, `alpha_scale` per module unlike alpha / rank) and loaded through its `load_lora`; the engine loads the same files through `RecipeLoraMerge` with gated adapters and the per-step 1.6 schedule.

One ai2v call, velocity relative RMS, bound 1e-5 set before the run: no LoRA 2.7e-7; the 1.5 path (reference `merge_lora` at 0.8, engine a gated term at 0.8) 2.2e-7; the 1.6 mix at alpha 1.0 over 4 steps, steps 0 and 4, 2.3e-7 and 2.3e-7; at alpha 0.5 over 3 steps (the demo's defaults), steps 2 and 3, 2.5e-7 and 2.3e-7.

Each LoRA state is 5.4e-2 to 8.9e-2 from the run without one. The engine's 1.6 recipe runs alpha 1.0 over 4 steps; the demo script defaults to 0.5 over 3. **Not covered:** BF16 or INT8 weights and BF16 LoRA arithmetic (what the released runs use), the real LoRA files, a device.

## LongCat-Video-Avatar multi-speaker (tiny config)

✅ (tiny config only)

Engine `c2526b65e` plus the change that added this row. **2026-11-27, CPU F32, tiny random model (2 blocks, hidden 64, 4 heads, 4 audio tokens a track).** Reference meituan-longcat/LongCat-Video @ `58eb336` in the `hartsy-ref:cpu` image (torch 2.15.0, CPU), dumper `tests/python-reference/longcat_avatar/dump_longcat_avatar_multi.py` (its docstring lists the stubs and the transcribed parts: the demo's mask construction, the DiT's mask downsample and the guided loops).

Seven DiT calls (from an image with given and with default boxes; continuation uncached and through the KV cache; three tracks with a fourth region, uncached image and cached continuation; an empty region): per block the reference attention map, query and key positions and audio cross-attention output, and the velocity, relRMS at most 6.0e-7 (limit 1e-5).

Guided three-pass loops (image, cached continuation): at most 2.9e-7. Token masks of 69 source sizes and box layouts: identical. Speaker audio layout, 9 cases of both timings: identical samples. Smallest top-two gap of a reference map 5.8e-7, so a token can change region between numeric paths.

The pinned demo cannot combine silent people with its default boxes (the dumper checks that it raises), so the engine refuses that request.

**Departures from the pin, both upstream pull requests still open on 2026-11-27** (head `58eb336`, no PR commit after 2026-11-19): the empty-region divisor is clamped to one (#159; the pin gives NaN), and the sequential soundtrack switches speakers where the conditioning does (#162; the conditioning tracks equal the pin's, checked by the dumper). #158 (short audio drops frames) and #160 (separator overlap-add) describe behaviour the engine already handles; #161 is the demo UI.

**Devices (same date, `26b1aaa45`, RTX 3060 12 GB, Windows, driver 610.88):** `LongCatDevicePathsGpuTests` 11 of 11 passed; the multi-speaker loops (from an image, continuation uncached, cached and with the cache offloaded) differ from the CPU F32 lane by at most 1.9e-6 absolute on CUDA (exact GEMMs) and Vulkan (bound 1e-5).

No real weights.

## LongCat device paths on CUDA and Vulkan (tiny config, synthetic weights)

✅ (tiny config only)

**2026-11-27, RTX 3060 12 GB (Windows, driver 610.88), commit `1a3856fa4` (#1416, merged as `161c64cb4`), 15 of 15 passed, 0 skipped.** `LongCatDevicePathsGpuTests` against the CPU backend, bound 1e-5 absolute on the final latent: the uncached avatar modes, 3-row tiled self-attention projection and FFN, the offloaded KV cache, the gated DMD LoRA and the two-LoRA mix on both devices (CUDA worst 1.4e-6 under exact GEMMs; Vulkan worst 2.9e-6), and the cached video and avatar loops on Vulkan (worst 3.8e-6). `LongCatCudaParityTests` 4/4 and `LongCatDeviceResidencyGpuTests` 2/2 in the same run.

Tiles are forced to 3 rows, not the production 4,096. No recipe-level or real-weight run on either device.

## LongCat recipe device parity (tiny config, PR #1440)

✅ tiny config, CUDA and Vulkan vs CPU F32 (INT8 lanes are a smoke check, not parity)

**2026-11-27, RTX 3060 12 GB, code commit `28bbdbf24`: `LongCatRecipeGpuParityTests` 15 of 15 passed; `LongCatInt8LinearOpTests` 1 of 1 passed.** Dense lanes within 2e-3 of scale (CUDA worst 0.002%; Vulkan INT8 0.000%).

INT8 chain lanes, gross-error smoke at 5e-2 of scale: CUDA 1.6 chain 0.80, 0.72, 0.26%; CUDA 1.5 INT8 weights 0.45, 1.25, 1.62%; CPU-upstream dequant 0.80, 1.05, 0.34% (segments 0 to 2, % of scale).

Op-level, 35 avatar linears against the per-row int8 activation model (rounding as `w8a8_quant_rowwise_f32`, `w8a8.cu:96-108`), bound 1e-6 relative RMS: every linear at most 6.0e-8. No real weights.

## LongCat-Video-Avatar 1.6 real-weight run (INT8 base, LoRA A and B), RTX 4090

🔬 ran; not verified and not parity

**origin/main `d1a618ee1`, `numerics.tileFromDevice` off, 640x368, seed 1234, speech `speech_fox_join_x2_7p44s.wav`, portrait `portrait_anime_stylised_crop.png`.** Return code 0; 0 OOM or NaN lines.

Single 93 frames: wall 369 s, GPU-wide peak 20,305 MiB (engine 19,502), steps 31.2 to 31.6 s, sha256 `f9436d4522acbf3d068a49bb7300635c2d0342fac75cba5e33eaed4201643654`.

Chain 173 frames: wall 718 s, GPU-wide peak 20,501 MiB (engine 19,694), steady steps 31.6 to 38.6 s plus one step of about 63 s per segment, segment 2 planned 6 resident blocks of 48 (segment 1: 12), sha256 `1c394f169e940d191dd1da19659e477b6c78bf0b4673fb528ed5ecacd1163b25`.

Viewed frames keep identity; mean luma 204 to 208; no tiling, colour shift or black frames. Mouth opens and closes with blinks in the sampled frames. Chain against single, from the lossless PNGs: **frame 0 is bit-identical** (the earlier frame-0 difference came from the H.264 mp4s).

Frames 1 to 92 differ: raw MAD 1.14 at frame 1, mean 1.81 over frames 0 to 92, max 4.00 at frame 4; PSNR 31.7 dB at frame 46 and 29.9 dB at frame 92. The cause is untested: nondeterminism or the chain path.

Seam between frames 92 and 93: raw MAD 8.56, against a mean of 3.60 and a maximum of 12.63 elsewhere, inside a high-motion stretch. Caveats: **lip sync not verified**; **not deterministic**: a same-seed repeat (JOB AK, same binary `d1a618ee1`, arguments, inputs and seed, RTX 4090, rc 0) matches only frame 0.

Frames 1 to 92 differ: raw MAD mean 1.426, max 3.685 at frame 92; 0.62 at frame 1, 2.30 at frame 9, about 1.0 over frames 18 to 36, about 1.5 over frames 40 to 66. The chain's first segment against JOB AA's single run (mean 1.81, max 4.00) is consistent with run-to-run nondeterminism; it does not show a chain-path change.

AK wall 441 s against 369 s; its steps 2 to 5 took 43 to 68 s while other light CPU work ran, cause not ruled out; peaks 20,385 and 19,534 MiB. Evidence: `/home/hartsy/evidence/longcat-avatar-1.6-ak/` (analysis-ak.txt).

The step where the runs first differ is not recorded: the CLI writes no per-step latents; the clean step timing is the single run only (31.2 to 31.6 s), since the chain's later steps may have overlapped other jobs, including another job's Vulkan init for about 14 s.

Against the 1.5 output (a different model, not a parity check): frame 0 PSNR 42.5 dB, frame 46 16.8 dB.

## LongCat avatar driving features: Whisper residency (a9-M4)

✅ (one real-weight CUDA check)

**Real Whisper-large-v3 on an RTX 3060 (server), `5fa6d204f` (#1324, merged as `d1a618ee1`), 1 of 1 passed.** `LongCatWhisperResidencyGpuTests` reads the driving features, calls `FreeWeights` on the encoder, and reads them again.

Free VRAM 11,462 MiB before the first read, 8,142 after it, 10,852 after `FreeWeights` (2,710 MiB released). Re-upload read 793 ms; features bit-identical; peak GPU-wide 3,777 MiB. Host memory was not verified.

Weights: `openai--whisper-large-v3/model.safetensors`, 3,087,130,976 bytes (sha256 a8e94b85…, the pin of `06f233fe`; the size first recorded here, 3,087,131,736, was wrong). Reported 2026-11-26. Not measured here: the VRAM saving inside a full 640x368 generation.

## LongCat-Video-Avatar 1.6 INT8 release against its BF16 base

🔬 one weight of each of the 22 linear types; weights only

**2026-11-27, CPU, `main` `a8e83ad7b` plus the change that added this row, release revision `acfc6282`, 1 of 1 passed.** `LongCatInt8ReleaseTests.TheReleasedInt8WeightsAreTheReleasedBf16WeightsWithinHalfAStep` on those 22 weights and their scales (block 0 for the per-block types), range-read from `base_model_int8` (shards 1 and 4) and `base_model` (shards 1 and 6) into files of the same names.

Every element is within half a quantization step of the BF16 weight (largest 0.5000 steps), every row scale is that row's largest absolute weight over 127 (relative error at most 5.7e-8), no level is -128 and no scale is zero. Relative RMS 0.45% to 1.54%, and 5.16% for `cross_attn.proj`.

The CPU widening to F32 equals level times scale truncated to BF16 on every element. Not covered: the same linears of blocks 1 to 47, a forward on these weights, whole-file hashes (only ranges were read).

## LongCat-Video-Avatar 1.5 INT8 release against its BF16 base

🔬 one weight of each of the 22 linear types; weights only

**2026-11-27, CPU, `main` `261a420fe`, release revision `92016c71d`, 1 of 1 passed.** The test of the 1.6 row on the same 22 linear types and scales of the 1.5 release (block 0 for the per-block types), range-read from `base_model_int8` (shards 1 and 4) and `base_model` (shards 1 and 6).

Every element is within half a quantization step of the BF16 weight (largest 0.5000 steps), every row scale is that row's largest absolute weight over 127 (relative error at most 5.3e-8), no level is -128 and no scale is zero. Relative RMS 0.45% to 1.54%, and 5.16% for `cross_attn.proj`.

The CPU widening to F32 equals level times scale truncated to BF16 on every element. Seven of the 22 BF16 weights are byte-identical in the 1.5 and 1.6 releases (the timestep and caption embedders, the final adaLN projection, and `blocks.0` `adaLN_modulation.1` and `cross_attn.proj`); the other 15 differ.

On those seven the two INT8 forms differ in under 0.02% of the levels, by one, and in some row scales by at most 1.1e-7 relative. Not covered: the same linears of blocks 1 to 47, a forward on these weights, whole-file hashes (only ranges were read).

## LongCat-Video-Avatar 1.5 GGUF repacks against the BF16 release

🔬 released weights: block 0 and the shared tensors, no generation; CUDA on a tiny config only

**2026-11-27, CPU, commit `dc68fa5c0` (HartsyAI/HartsyInference#1479, `main` merged at `5efb88c7e`), clean tree; `vantagewithai/LongCat-Video-Avatar-1.5-GGUF-ComfyUI` at `352f5b9a71ca` (a community repack in the ComfyUI Wan layout, MIT licence, ungated); release revision `92016c71d`.** Eight of its 13 files, together holding all ten quant types (`Q2_K`, `Q4_K_S`, `Q4_K_M`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`), downloaded whole with their sha256 matching the repository's. `LongCatGgufReleaseTests` on each: all 57 checked names of the release map to the repack's tensors, the 49 stored tensors it keeps in F32 or BF16 are the release's values, every quantized part of block 0 (14 a file) decodes within its type's bound, the joined `qkv` and `kv` weights' first part does not match the second part's rows, and the whole file opens at depth 48 with 1,608 tensors.

Largest relative RMS per type (bound): `Q2_K` 0.33 (0.5), `Q3_K` 0.18 (0.25), `Q4_0` 0.12 (0.2), `Q4_1` 0.095 (0.15), `Q4_K` 0.086 (0.15), `Q5_0` 0.064 (0.1), `Q5_1` 0.046 (0.08), `Q5_K` 0.042 (0.08), `Q6_K` 0.021 (0.05), `Q8_0` 0.0083 (0.02).

**The first `Q8_0` per-element bound, 0.57 of the stored scale, failed** on two weights (67,908 and 1,375 elements, worst 2.6 times the bound): it assumed a normal F16 scale, and these blocks' scales are subnormal.

The bound now in the test, half a step plus 127.5 half-spacings of the stored F16 scale, was derived from the format after that failure; the file passes it at `dc68fa5c0`. The failing run was on `main` `de181ecc1` with the change not yet committed.

**CUDA, tiny config, synthetic weights:** `LongCatGgufCudaTests` at the same commit `dc68fa5c0` on an RTX 3060 (Windows, driver 610.88), 1 of 1 passed, forward relative RMS against the CPU with the LoRA gated off and on 2.2e-3 to 3.9e-3 (bound 1e-2, set before the run) for `Q8_0`, `Q4_0`, a `Q4_0`/`Q8_0` mix and `Q5_1` (widened to BF16 on the host, as on any backend without its dequant kernel).

Not covered: the quantized weights of blocks 1 to 47, the other five files, a generation from a repack, the release LoRA on these weights, and planning through the CLI. No parity with ComfyUI or the reference is claimed.

## LongCat-Video-Avatar 1.6 FFN projections as FP8 weights

(`numerics.longcatFp8Ffn`) 🔬 four released weights quantized, no forward on them; CUDA on a tiny config only

**2026-11-27, CPU, commit `37c597368` (HartsyAI/HartsyInference#1483 with #1479 at `f94336b27` merged), clean tree; release revision `acfc62824420`.** `LongCatFp8FfnReleaseTests` on `base_model` `ffn.w1` and `ffn.w3` of blocks 6 and 9 (range-read): each FP8 E4M3 weight's scale is the BF16 weight's largest magnitude over 448, every element is within half an FP8 step of the BF16 value except at one known edge, and the relative RMS is 2.65% on all four.

The edge: the engine's FP8 encoder caps a subnormal at 7 x 2^-9, so a value in the top half step below 2^-6 of the scale rounds down instead of up (1,208 to 1,730 elements a weight, within one step).

Weights only: the reference also quantizes these layers' activations through Transformer Engine with delayed scaling, which the engine does not do, so no parity with the reference's FP8 mode is claimed.

**CUDA, same commit `37c597368`, tiny config at 48 blocks, synthetic weights, RTX 3060 (Windows, driver 610.88):** relative RMS against the CPU, LoRA gated off and on, 3.4e-3 and 1.0e-2 under the default GEMMs, where the BF16 DiT of the same run gives 3.3e-3 and 1.0e-2, and 1.3e-3 and 2.4e-3 under exact GEMMs; `LongCatFp8FfnCudaTests` 1 of 1 passed.

**Its first bound, 1e-2 absolute, failed** (1.004e-2 with the LoRA on): the BF16 DiT misses it too (1.011e-2), so it did not allow for 48 blocks under TF32. That run was on the merge of `6a8fde95e` and `dc68fa5c0` before it was committed.

The test now bounds the exact lane at 5e-3 and the default lane at 1.5 times the BF16 drift; both were set after that measurement.

The selected weights are marked off the backends' native FP8 GEMMs, which quantize activations to FP8, through LoRA attachment too, and the recipe turns cached weight casts off with the knob (checked on that card).

**The native routes themselves were not exercised:** `LongCatFp8FfnRouteTests` skips on this card and its Vulkan driver, which have none; it needs a CUDA device of SM 8.9 or later, or a Vulkan device with FP8 cooperative matrices. Not covered: the other 76 weights on released values, a forward or generation on released weights.

## LongCat-Video-Avatar 1.6 block 0 on Vulkan against the CPU (released BF16 weights)

🔬 one block, seeded inputs; device agreement, not reference parity

**2026-11-27, RTX 3060 12 GB (Windows, driver 610.88), `main` `a892d264c` plus the pull request that added this row, release revision `acfc6282`, 2 of 2 passed, 0 skipped.** `LongCatRealBlockVulkanTests`: self-attention, text cross-attention, audio step and FFN of `blocks.0` (33 tensors, 656,614,912 bytes, range-read from `base_model` shard 1), 3 x 8 x 8 tokens with one conditioning frame, 32 text rows, 32 audio tokens a frame, all inputs seeded Gaussian.

Bounds were set before the first run, on the relative RMS against the CPU: F32 GEMMs (`EnableF16Gemm` off) 1.85e-6 (bound 1e-4), default F16 GEMMs 4.26e-4 (bound 1e-2). The output has an RMS of 4.16 and a largest magnitude of 779.

Worst absolute difference: 9.8e-4 with F32 GEMMs, on an element of -779; 0.32 with F16 GEMMs, on an element of 382 (Vulkan 382.3). Worst single token row's relative RMS: 5.3e-6 and 1.6e-3. No non-finite value. Not covered: blocks 1 to 47, activations of a real run, the key and value cache, the denoise loop, the recipe.

## LongCat refusal on a backend that cannot hold the DiT

🔬 stand-in backend on the CPU, and a real Vulkan device on headers; no released weights loaded

**2026-11-27, `main` `a892d264c` plus the pull request that added this row.** `LongCatWeightFitTests`, 12 of 12 passed (11 on the CPU, and one on an RTX 3060 through Vulkan: a real device that holds the tiny weights is not refused), on tiny BF16 and INT8 releases: a backend with no streaming cache whose total memory less the 2 GiB reserve is one byte short of the weights is refused through `VideoPlanning.PlanAsync` with `video.memory.weights_do_not_fit` and both sizes; the exact fit, a streaming cache and the CPU pass; a recipe constructed past the planner is refused before it loads; the size read from the shard headers equals the bytes of the weights after the engine's widening.

Also run once, uncommitted: the engine's size and refusal functions on a real Vulkan backend (RTX 3060) over header-only sparse copies of the released 1.6 shards gave 31,705,833,600 bytes for `base_model` and 63,400,616,064 for `base_model_int8` widened to F32, each refused (29.5 GB and 59.0 GB against 9.8 GB usable of 11.8 GB).

No released weight was loaded in that run.

## LongCat VAE weights: the engine's Wan 2.1 VAE against LongCat's own

✅ weights and latent constants only

**2026-12-03, CPU, `main` `a5505456a`, `tests/python-reference/longcat_vae/check_vae_weights.py` (torch 2.6.0, safetensors, this PC's Python 3.12).** The engine loads LongCat's VAE as the side model `Comfy-Org/Wan_2.1_ComfyUI_repackaged` `split_files/vae/wan_2.1_vae.safetensors` (BF16, original Wan names, 253,815,318 bytes); the reference loads `meituan-longcat/LongCat-Video` `vae/diffusion_pytorch_model.safetensors` (F32, diffusers `AutoencoderKLWan` names, 507,591,892 bytes) with `torch_dtype=torch.bfloat16` (`run_demo_avatar_single_audio_to_video.py` line 98 at `58eb336`).

Paired by value: all 194 tensors of the Comfy file equal, bit for bit and in shape, a distinct tensor of the diffusers file rounded to BF16; none left over on either side. The config's `latents_mean` and `latents_std` equal `Wan21VaeLatentNorm`, which the engine's Wan 2.1 encoder and decoder apply.

**Not covered:** the encode and decode numerics (the engine's VAE arithmetic against the reference's BF16 run on real latents); the name mapping itself (pairing is by value).

## LongCat-Video-Avatar 1.6 per-stage on released weights (two blocks, CPU)

🔬 two blocks, step 0; with `numerics.longcatBf16Residual` on, at the floor except `audio_proj`

**Checkpoint:** `meituan-longcat/LongCat-Video-Avatar-1.6` @ `acfc6282` INT8, cut to blocks 0-1, loraA and loraB at step 0 of the 1.6 mix. **Backend:** `CpuBackend`, Release, `main` `a5505456a`, 2026-12-03 (first run at `b3bac0d4d`, 2026-11-29; same table).

**Reference:** LongCat-Video @ `58eb336` on the CPU, torch 2.6.0, the GPU's BF16 arithmetic replaced by F32 math rounded once per linear, convolution and attention (not a GPU run). **Floor:** that reference in F64. **Metric:** relative RMS at 35 stages, timesteps 1000 and 979.98, seed 1234, latent [1,16,5,46,80].

**Knob on:** BF16 stages within about 10% of the floor (block 0 `self_attn` 7.6e-4 / 7.1e-4, block 1 `cross_attn` 4.1e-3 / 4.2e-3, velocity 1.22e-3 / 1.19e-3); `audio_proj` 1.17e-5 / 1.9e-7 (3 elements one BF16 step off; cause not found).

The F32 rows before a cast read higher because the engine probe records them after rounding. **Knob off (default):** 2.3e-3 from `x_embedder` on; velocity 3.26e-3. **Harness:** `tests/python-reference/longcat_avatar_stages/` and `LongCatReleasedStageDumpTests` (Integration, `HARTSY_LONGCAT_STAGE_INPUTS`).

**Not covered:** blocks 2-47, later steps, any GPU, the cached pass, the default-off decision.

## LongCat DiT self-attention in F16 on CUDA (`numerics.longcatAttentionF16`, on by default; `false` is the exact F32 opt-out)

🔬 engine F16 against engine F32 on released weights; not reference parity

**2026-12-03, RTX 3060 12 GB, PR #1590 (`e1e4c9fb2`), 1.6 INT8 with LoRA A and B, 480x272, 17 frames, 8 steps, seed 1234, the same image and audio in both arms.** The block self-attention plans `cudnn.f32.sat` (F32 operands cast to F16) instead of `materialized` or `tiled.f32`; the text and audio cross-attention stay F32.

Per-step latent relative RMS, F16 against F32: 7.0e-5 at step 0 rising to 7.5e-4 at step 7; the model output 2.2e-3 at step 0, then 8e-4 to 1.2e-3; every value finite; frames PSNR mean 63.0 dB, min 59.0 dB (17 frames). The run-to-run spread of the F32 arm was not measured.

Speed: SDPA op total (synced per-op profile, whole run) 30.9 s F32 against 15.1 s F16; wall time per step unchanged (142 against 144 s), because this card streams every block on each forward.

The block's call alone (32 heads of 128, unmasked, `LongCatAttentionRouteGpuTests`): 2,550 tokens 22.9 against 6.9 ms, 7,600 tokens 222 against 47 ms, 16,384 tokens 1,034 against 223 ms, 37,440 tokens 6,160 against 1,070 ms; F16 against F32 output 3.4e-4 relative RMS at each size.

Not covered: the 4090, 832x480 and longer clips, multi-speaker (its reference map runs through the same layer). The strict device lanes (`LongCatRecipeGpuParityTests`) pin the knob false.

## LongCat-Video-Avatar 1.6 INT8 on the RTX 4090 (24 GB): F16 attention, streaming, chains, and through SwarmUI

🔬 engine F16 against engine F32 attention, step times against upstream Python, and runs; not reference parity

**2026-12-03 and 2026-12-04, engine `main` after PRs #1590 (F16 attention), #1575 (host copies of streamed blocks) and #1597 (chain estimate), RTX 4090 24 GB, a live SwarmUI and a remote-desktop app on the card, 1.6 INT8 with LoRA A and B, seed 1234, a portrait PNG and an 11 s speech WAV substitute.** **Metric 1, F16 against F32 attention (832x480, 29 frames, 8 steps):** per-step latent relative RMS 4.1e-5 (step 0) to 6.5e-3 (step 7), all finite; frames PSNR mean 58.2 dB, min 49.2 dB.

**Metric 2, step time:** 832x480x29 steps 3 to 8 from about 10.4-10.9 s to 6.2-6.8 s (wall 237 s to 160 s); 640x608: 17 frames 3.8 s/step (was 5.15; upstream Python bf16 flash 2.93), 49 frames 10.4 s (was 22.3; upstream 8.76); 832x480x93 21.6 s/step (was 92 s), every block streamed, peak 21.0 GB, and the upstream reference ran out of memory there.

**Chains at 832x480:** 133 frames 564 s and 241 frames 797 s, no OOM, whole-card peak 20.9 GB; MP4s hold 133 and 241 frames at 25 fps with matching audio. **Through SwarmUI:** the model lists, the frame-count and missing-separator refusals fire, a 93-frame clip and a 133-frame chain at 640x608 completed.

**Does not show:** lip sync (no metric, substitute speech), parity of a chain or of whole-model output with upstream, bit-identical reruns (two identical runs: frames PSNR mean 49 dB, min 42 dB), or Vulkan, multi-speaker or real separation runs.

Details and not-verified list: [run details](#longcat-video-avatar-16-on-the-rtx-4090-run-details-2026-12-04).

## Block-sparse attention (`IBackend.BlockSparseAttention`, LongCat-Video 720p refinement)

✅ CPU F32 (operation only)

**2026-11-27, engine `01972bb7d`, CPU F32 against the pinned reference's own Triton kernel** (`flash_attn_bsa_3d`, meituan-longcat/LongCat-Video `58eb336`, torch 2.6.0+cu124, triton 3.2.0, RTX 3060, `TRITON_F32_DEFAULT=ieee`, `TORCHDYNAMO_DISABLE=1`; the head-dim-128 case with the kernel preset's `num_stages` at 1, because its default 3 needs more shared memory than the card has).

Seven synthetic cases (head dim 16, 32, 64 and 128; the shipped 4×4×4 blocks at sparsity 0.9375; unequal query and key grids and blocks; a truncating block count; no selected block): all 1192 selected block indices of 396 query-block rows equal; relative RMS over every output element 3.7e-7 to 4.7e-7 where blocks are selected, zero outputs equal where none is (bound 1e-5, `BlockSparseAttentionReferenceParityTests` with `HARTSY_LONGCAT_BSA_DIR`); sampled rows in the ordinary lane 3.7e-7 to 4.9e-7.

Against dense attention under a mask the test builds itself, 5 random shapes: 2.1e-7 to 6.2e-7. **Not covered:** the reference's CDF mode (not ported), BF16, CUDA and Vulkan (the next two rows), any checkpoint or pipeline.

In BF16, which the pipeline runs, the same kernel read other key blocks than in F32 for 4 of the 396 query-block rows, and its output moved by a relative RMS of up to 0.13 on these random inputs. Dumper: `tests/python-reference/longcat_bsa/`.

## Block-sparse attention on CUDA (`block_sparse_attention.ptx`)

✅ CUDA against the CPU reference (operation only)

**2026-11-27, engine `5d27c0979`, RTX 3060 12 GB, driver 610.88, Windows 11.** `BlockSparseAttentionGpuTests`, 29 passed, 0 skipped: selected key blocks equal to the CPU reference, among them 2640 and exactly 12152 key blocks and near-tied block scores; F32 output relative RMS at most 4.7e-7 (2.1e-6 in the 2640-block case, 5.9e-7 in the 12152-block case), and 2.6e-7 to 3.8e-7 against the pinned reference kernel's F32 vectors (bound 1e-5); BF16 outputs relative RMS at most 4.7e-5 (bound 1e-4).

NaN keys and queries, tied scores, all-excluded logits and no selected block agree. `hartsy-opparity check --op blocksparse --backend cuda`: 12 of 12 against the CPU, including the BF16 output equal to the kernel's own F32 result rounded to nearest even.

**Not covered:** the 4090, Turing (no build), any checkpoint or pipeline. [Times](../../../benchmarks/attention/reports/block-sparse-3060.md), measured at `c665f9ca8` with the same kernel file.

## Block-sparse attention on Vulkan (`block_sparse_*.spv`)

✅ Vulkan against the CPU reference (operation only; small grids)

**2026-11-27, engine `5d27c0979`, RTX 3060 12 GB, driver 610.88, Windows 11.** `BlockSparseAttentionVulkanTests`, 30 passed, 0 skipped: selected key blocks equal to the CPU reference, among them 2640 and exactly 7680 key blocks and near-tied block scores; F32 output relative RMS at most 5.3e-7 (2.1e-6 in the 2640-block case), and 2.6e-7 to 3.8e-7 against the pinned reference kernel's F32 vectors (bound 1e-5); BF16 outputs relative RMS at most 4.9e-5 (bound 1e-4).

NaN keys and queries, tied scores, all-excluded logits and no selected block agree, and so does a call split into one submission per workgroup column. `hartsy-opparity check --op blocksparse --backend vulkan`: 12 of 12 against the CPU.

At `3f811e0e7` the same class ran 34 of 34: those cases and a call split at the default size (14,080 tokens, 8 heads, F32 output relative RMS at most 7.1e-7), block means divided by 27 where a reciprocal divide would select other blocks, a NaN value in a BF16 output, and the refusal past the storage-buffer range; the driver logged no event.

**Not covered:** a captured step graph, the larger calls of the [timing](../../../benchmarks/attention/reports/block-sparse-3060.md#vulkan) (timed, not compared), other GPUs and drivers, any checkpoint or pipeline.

## LongCat-Video-Avatar 1.6 on the RTX 4090 run details (2026-12-04)

The long form of the row "LongCat-Video-Avatar 1.6 INT8 on the RTX 4090 (24 GB)" above. Engine `main`, measured 2026-12-03 and 2026-12-04 on an RTX 4090 24 GB with 62 GB of host RAM; a live SwarmUI (about 440 MiB) and a remote-desktop app (about 420 MiB) shared the card. Inputs were a portrait PNG and an 11 s speech WAV substitute, so no lip-sync judgement was made.

- **F16 attention (PR #1590, `numerics.longcatAttentionF16`, on by default for CUDA; `false` is the exact opt-out), profile:**  before it the main DiT self-attention ran on the F32 tiled route: SDPA 41.2 s of a 133 s op sum, one shape 37.1 s at 96.6 ms per call. With it that shape is 17.1 ms per call (5.6 times faster) and the SDPA total is 9.9 s.
- **Step times, 832x480, 29 frames, 8 steps, seed 1234:**  F32 route steps 3 to 8 about 10.4 to 10.9 s, F16 route about 6.2 to 6.8 s (-38%); wall 237 s to 160 s.
- **Step times at other sizes (F16 against the F32 route, and upstream Python bf16 flash attention):**  640x608, 17 frames: 3.8 s per step (was 5.15 s; upstream 2.93 s, 1.3 times). 640x608, 49 frames: 10.4 s (was 22.3 s; upstream 8.76 s, 1.2 times). 832x480, 93 frames: 21.6 s (was 92 s, 4.3 times faster); every block streamed, 15 GB per forward, resident prefix 0 of 48, peak 21.0 GB. The upstream reference does not fit 24 GB at 93 frames: its LoRA-mix forward ran out of memory.
- **Accuracy, F16 against F32 attention:**  on the 4090 (832x480, 29 frames) per-step latent relative RMS 4.1e-5 (step 0) to 6.5e-3 (step 7), all finite; frames PSNR mean 58.2 dB, min 49.2 dB. On the real 1.6 weights on the RTX 3060 (480x272, 17 frames) latent relative RMS 7.0e-5 to 7.5e-4, frames PSNR mean 63.0 dB, min 59.0 dB (row above).
- **Host copies of streamed blocks (PR #1575):**  the model disk of the 4090 box is a two-disk HDD RAID0 (about 318 MB/s), and copies helped little there (steps 96 s to 92 s, measured before the attention fix) because the step is compute bound. On a 12 GB PC with an HDD the second forward went from 146 s to 99.7 s with 6 GB of copies.
- **Chain memory estimate (PR #1597):**  the refusal counted 14 rows per token of activations with no attention dtype term; with F16 attention it counts 12 (measured 10.7 to 12.7 on the 3060 harness), so 832x480 chains pass the planner. 133 frames (2 segments): 564 s wall, planner need 21,064 MiB against 22,108 MiB free (1,045 MiB spare), real whole-card peak 20,925 MiB, no OOM. 241 frames (3 segments): 797 s, 1,151 MiB spare, peak 20,857 MiB. The MP4s hold 133 and 241 frames at 25 fps; audio lasts 5.32 s and 9.64 s, equal to the video.
- **Through SwarmUI (a separate instance; extension `main` with #65 and #66; engine alpha.461):**  the 1.6 INT8 model lists as "LongCat-Video-Avatar (speech and image to video)" with no sidecar. "LongCat Avatar Total Frames" refuses 134 frames and names 133 and 137. "Separate Vocals" refuses when the Kim_Vocal_2 file is missing, names where to put it and never downloads. A 93-frame 832x480 clip took 284 s wall (H.264, 25 fps, 3.72 s, audio 3.72 s). A 133-frame chain at 640x608 (832x480 chains were refused by the estimate before #1597) took 507 s, 5.32 s with matching audio. The 11 s speech default is cut to the 9.64 s limit with a log message.
- **Determinism:**  same-seed reruns differ at float level only: frames PSNR mean 49 dB, min 42 dB between two identical engine runs, so the engine is not bit-identical.
- **Not verified:**  lip sync (no metric); per-block layer diff beyond CPU blocks 0 and 1; parity of the chain against an upstream reference chain; the umT5 fp8 against bf16 text encoder comparison; Vulkan; multi-speaker with real weights; a real separation run (the Kim_Vocal_2 file was absent); 12 GB cards run every block streamed and are bound by disk and RAM (about 4.4 min per step at 480x272, 17 frames, on an HDD without enough free RAM).
