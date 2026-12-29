# Memory campaign evidence, 2026-12-26 to 29 UTC

Windows i7-9700K, .NET 10, local weights. Initial comparison against `639a1ceb6` with other jobs active.
Results span revisions. See [GPU runs](CUDA.md), [earlier executions](ARCHITECTURES.md) and [replay](README.md).
The original [measurement log](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md) records individual revisions, thresholds, failures and skipped tests.

## December 29 CPU runs

These runs used the existing checkpoints at engine revision `36bcd9b50`, Linux x64, .NET 10, eight AMD EPYC 7713
vCPUs and a 64,000,000,000-byte cgroup. Each launched in a fresh process with at least 60,900 MiB of host room. The runner
verified the staged files against SHA-256 digests of the local payloads. The measurements below exclude staging.
They supplement the December 28 snapshot. They do not alter its counts.

| Case | Execution and output | Peak working set |
|---|---|---:|
| LiveMusic, Magenta RT3 base + SpectroStream | The [two-frame recipe](README.md) completed in 25.980 s with a 28 GiB RAM launch guard and a 22 GiB process cap. The configured 32 GiB commit guard did not apply on Linux. | 16.98 GiB |
| Decision, Nemotron NVFP4 | Three different saved requests through `DecideAsync` took 55.498 s cold, then 35.534 and 134.705 s with the same engine. | 22.75 GiB |
| Text, Nanbeige4.3 3B Q8_0 | Returned the expected five-character city name in 27.857 s. Greedy, thinking off, 96-token ceiling and 40 GiB RAM limit. The earlier short CUDA trials remain separate. | 27.30 GiB |
| Speech, Haru 4B duplex | Completed in 164.112 s with speak-first, a 24-frame cap and seed 42. The 24 kHz mono PCM16 output had 54,400 samples, with a range of −11,413 to 21,751. Speech content was not graded. | 15.53 GiB |

The Magenta WAV contained 3,840 stereo PCM16 samples per channel at 48 kHz. The first 1,920 samples on each
channel were silent lookahead. The next 1,920 ranged from −156 to 157 on the left and −184 to 190 on the right.
This covers the first varying frame. Sustained playback and perceptual quality remain unverified.

Nemotron matched the expected choices and input token counts. Maximum absolute differences were 0.000002024
against `nemotron_decision_reference.json` and 0.000393 against `nemotron_upstream_answers.json` (BF16).
The respective limits were 0.00001 and 0.001. Immediately after disposal, live mapped bytes returned to zero
but `NativeBuffer.LiveBytes` measured 7,466,991,616 bytes above the starting value.

The [ownership fix](https://github.com/HartsyAI/HartsyInference/pull/2112) reran those three requests with the
same checkpoint and runtime, substituting the LLM assembly from `b43b8cfec`. Both counters started and ended
at zero without forced garbage collection. Both runs had 7,090,089,840 mapped bytes and 18,774,835,200 live
native bytes while loaded. The maximum errors for each request were unchanged. Peak working set was 22.74 GiB.
The retry used a 16-vCPU EPYC 7713 worker with .NET and OpenMP set to eight threads. The machines differed,
so the elapsed times are unsuitable for a throughput comparison.

Muse Glimmer 1.5 30B Q4_K reproduced a separate output failure. With greedy decoding, thinking disabled
and a limit of eight tokens, the original CLI exited successfully in 178.926 s but saved zero characters.
The independent check failed. The recorded recipient identified the internal channel. Substituting the
Engine and LLM assemblies from the [direct reply fix](https://github.com/HartsyAI/HartsyInference/pull/2117)
on the same worker produced the expected digit in one sampled token in 166.756 s. Assembly digests matched.
Peak working sets were 14.13 GiB before and 14.12 GiB after. Different completion lengths prevent a speed
comparison. This test covers a text-only request without tools.

## December 29 CUDA executions

Linux x64, driver 595.112.07 and .NET 10 at `36bcd9b50`. The workers verified file digests before
inference. Wall times below exclude staging. GPU figures are samples from the device, so brief allocations
can exceed the recorded values. The host column uses the process high-water mark.

| Case | Output check | Host peak | Sampled GPU usage |
|---|---|---:|---:|
| DeFormer S, H100 80 GB | 12 varying stereo stems, each with 95,927 frames at 44.1 kHz. The request took 48.179 s. | 3.09 GiB | 2,007 MiB |
| SheetSage2 BF16, A100 80 GB | A synthetic 16 s scale exercise completed one window in 1,000 ticks without truncation. Both score renderings had a key and both voice markers. | 4.78 GiB | 3,959 MiB |
| PixRenderer, A100 80 GB | The SDK returned one 1,280 × 704 RGB24 frame in 14.155 s. Its bytes varied from 0 to 246 and differed from the input. Seed 42, no appearance reference. | 9.94 GiB | 11,119 MiB |
| JiT World, Ref2VA r128, H100 80 GB | The 35-file input set produced 17 frames at 832 × 480 in 125.739 s. Mapped and native counters both returned to zero. | 6.53 GiB | 7,763 MiB |

The A100 tests ran as separate processes on the same worker. SheetSage2 took 41.93 s including
34.898 s of backend startup. PixRenderer took 15.57 s including 0.763 s of startup. Both ended at their
initial native and mapped byte counts. During the PixRenderer frame callback, backend free memory had
fallen by 12.14 GiB since initialization. The lower polling result alone would underestimate the required
space. These tests cover execution and output structure. They leave separation quality, transcription
accuracy and multi-frame video parity open.

### Clef-2 Q4_K_M comparison

The initial H100 decision loaded and returned the expected choice. The urgency score was 2.6202.
It missed the historical 2.5859 smoke value by 0.0343, outside the comparison tolerance of 0.02.
The first verifier stopped there. The [earlier RTX 4090 test](https://github.com/HartsyAI/HartsyInference/pull/1884#issuecomment-7803676088)
established execution. It did not establish full-trunk probability parity across devices.

A second H100 ran the same 455-token request on the same 33,014,210,912-byte checkpoint
(SHA-256 prefix `3ec0af46ba4b`). The verifier recorded cold and warm responses before applying the
unchanged historical comparison. Each row used a fresh process. The limited runs set
`vram.qwen4ExpertCacheMb` to 2,304.

| Engine | Cache | Experts seeded | Cold / warm | Peak working set | Sampled GPU usage |
|---|---|---:|---:|---:|---:|
| `818239aaa` | Auto | 10,240 | 17.266 / 0.527 s | 35.60 GiB | 22,263 MiB |
| `36bcd9b50` | Auto | 10,240 | 15.393 / 0.485 s | 35.62 GiB | 20,239 MiB |
| `818239aaa` | Limited | 1,360 | 19.012 / 0.830 s | 43.85 GiB | 7,275 MiB |
| `36bcd9b50` | Limited | 1,360 | 20.722 / 1.025 s | 43.89 GiB | 7,429 MiB |

All eight returned answer objects matched at the service's output precision. Each process returned
its native and mapped byte counters to zero. The limited runs traded GPU memory for a larger host
working set. All four processes still failed the separate historical urgency comparison. Its cause
remains unverified. Neither changing engine revision nor limiting the cache reproduced the earlier
score on this device.

## Architecture coverage on December 28 UTC

Count each distinct execution graph once. Prefer the smallest complete local package with sidecars. Verify the engine route
against GGUF metadata or package config. Revisit other sizes, quantizations or adapters for specific regressions.

70 completed catalog keys reduce to 54 representatives after grouping Whisper variants, BiRefNet generations, DA3 routes
and DepthPro2 sizes and excluding both Nanbeige runs without visible text. SDXL on the 4090 and Maxwell on CPU add two.
These **56 representatives span 11 modalities**. Direct Granite embeddings exercised a twelfth using a counted decoder.
Catalog entries may contain several graphs or lack weights. This snapshot establishes neither a coverage percentage nor parity.

| Modality | Campaign representatives with output | Campaign gaps and limits |
|---|---|---|
| Decision | — | Clef, Clef-2 and Nemotron fixtures. The [production Clef-2 GGUF head and tokenizer](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L102-L107) ran separately. No new full trunk run here. |
| Embedding | [Granite via the CPU service](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L80-L85) | Same decoder as Text. The Qwen3-Embedding HF component ran separately. A trained GGUF embedding checkpoint remains unverified. |
| Fx | `demucs`, `kim-vocal-2`, `resemble-enhance`, `voice-isolator`, `voice-isolator-realtime` | The realtime isolator is causal. DeFormer S timed out. |
| Image | `sd15`, `sdxl` | SDXL failed on the 3060. Klein has prior output only. |
| LiveMusic | — | A single Magenta RT3 frame returned lookahead silence. See the [two-frame run](#december-29-cpu-runs). |
| Mesh | `budget3d-idol`, `hunyuan3d-mini`, `hunyuan3d-part` | Idol, shape and P3-SAM are separate. See the historical mesh outputs for the other configurations. |
| Music | `musicgen`, `stableaudio` | MusicGen Small and Stable Audio Open Small ran. AudioGen shares a decoder but its loader remains untested end to end. |
| Restore | — | SeedVR2 conversion, host profile and phase fixtures. No complete checkpoint located. |
| Signal | `universal-brain-base` | Base case only. |
| Speech | `bark`, `chatterbox`, `cosyvoice`, `csm`, `f5`, `fishspeech`, `gptsovits`, `indextts`, `indextts2`, `kokoro`, `melotts`, `neutts`, `piper`, `pockettts`, `qwen3tts`, `sparktts`, `styletts2`, `zipvoice` | IndexTTS 2.5 ran. IndexTTS 2.0, Kyutai TTS and Haru have earlier results. Each speaker pack uses its parent architecture. |
| Text | `granite-moe`, `llama3`, `maxwell-v1-flash`, `qwen35` | Maxwell completed under an external Windows working-set limit. Both Nanbeige 3B quants generated tokens without visible text. Dense Qwen3.5 cannot verify [the reported MoE path](AUTO_PLACEMENT.md#qwen-regression). |
| Transcribe | `coheretranscribe`, `kyutaistt`, `moonshine`, `moonshinestreaming`, `whisper` | Moonshine's sliding-window encoder is separate. Kyutai recognition cannot verify synthesis. |
| Video | `bernini-r-1.3b` | Five PNG frames matched. FastFrames and PixVid have earlier full runs. |
| Vision | `birefnet`, `birefnet-v2-dis5k`, `da3-s`, `da3-mono-l`, `depth-anything`, `depthpro2-s`, `dinov2`, `dinov3-vitl16`, `grounding-dino`, `real-esrgan-x4plus`, `rmbg`, `sam3`, `yolo11` | BiRefNet general passed the shapes control after a zero portrait mask. YOLO used an explicit detector. |
| VoiceConvert | `openvoice`, `rvc` | Non-silent audio. Voice quality remains unchecked. |
| World | — | See the separate recording below and the [earlier SANA-WM CLI runs](ARCHITECTURES.md#prior-executions-outside-the-candidate-list). Cold SDK startup on this branch remains unverified. |

## Guarded CPU follow-up on December 27

[COVERAGE.csv](COVERAGE.csv) lists 324 catalog keys. [FOLLOWUP.csv](FOLLOWUP.csv) adds 218 recorded attempts.
113 finished, 95 failed preflight, five hit host pressure, four timed out and one hit a CPU dtype error. An interrupted
DINOv3 job lacked a report. Count each modality/model/variant once. A guard refusal alone says nothing about engine fit.

| Modality | Output | Unsuccessful | Preflight only | Untried | Total |
|---|---:|---:|---:|---:|---:|
| Decision | 0 | 0 | 0 | 2 | 2 |
| Embedding | 0 | 0 | 0 | 1 | 1 |
| Fx | 5 | 1 | 0 | 0 | 6 |
| Image | 1 | 0 | 2 | 53 | 56 |
| LiveMusic | 0 | 0 | 0 | 1 | 1 |
| Mesh | 3 | 0 | 4 | 15 | 22 |
| Music | 2 | 0 | 0 | 10 | 12 |
| Restore | 0 | 0 | 0 | 15 | 15 |
| Signal | 1 | 0 | 0 | 0 | 1 |
| Speech | 18 | 0 | 4 | 8 | 30 |
| Text | 5 | 0 | 2 | 71 | 78 |
| Transcribe | 7 | 0 | 0 | 2 | 9 |
| Video | 1 | 0 | 1 | 28 | 30 |
| Vision | 25 | 1 | 0 | 26 | 52 |
| VoiceConvert | 2 | 0 | 0 | 0 | 2 |
| World | 0 | 0 | 0 | 7 | 7 |
| Total | 70 | 2 | 13 | 239 | 324 |

## Maxwell CPU baseline on December 28 UTC

Maxwell-V1.0-Flash FP8, 38,588,885,068 bytes. At `26ff367e2` the unbounded worker hit the 8 GiB free-RAM floor after
451.734 s. A Windows 9 GiB working-set limit permitted the single-byte answer `4`. This was external OS enforcement.
The tiled BF16 head lowered the forecast private minimum to 68,755,456 bytes. Full-job fit remained unknown.

### Maxwell CPU alternating comparison on December 28 UTC

Main `f0f702850` and branch `98833146f` ran in fresh Windows CLI processes with .NET 10 Release builds and 257 matching PTX files. Each used the local 38,588,885,068-byte Maxwell-V1.0-Flash FP8 checkpoint, logical processors 4 and 6, 29 input tokens and an eight-token greedy budget with thinking disabled. CUDA was hidden. Windows applied the same external 9 GiB working-set limit and 8 GiB private commit limit to both builds. All four replies matched the expected single byte `4` and ended with `stop`. One output token gives no sustained decode rate.

| Arm | Initial free RAM / commit GiB | Minimum free RAM / commit GiB | Peak working set B | Job peak private B | Sampled private B | First token s | Wall s | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Main 1 | 23.95 / 34.69 | 13.65 / 32.40 | 9,663,750,144 | 1,984,241,664 | 1,984,204,800 | 529.193 | 570.641 | 193.578 |
| Branch 1 | 23.28 / 34.38 | 13.76 / 33.63 | 9,663,750,144 | 419,299,328 | 419,254,272 | 525.218 | 602.532 | 195.078 |
| Main 2 | 23.85 / 35.02 | 13.63 / 32.40 | 9,663,750,144 | 1,986,859,008 | 1,986,854,912 | 482.456 | 526.016 | 193.281 |
| Branch 2 | 24.04 / 35.15 | 12.10 / 31.80 | 9,663,750,144 | 419,311,616 | 419,278,848 | 421.802 | 512.328 | 197.812 |

Private job peak fell 78.9% in each pair. Both builds reached the working-set ceiling. Different cache and host conditions
preclude a throughput claim. See [guards, projection math and sampling](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L44-L73).

## Find a measurement

Use the linked line ranges for the original data. Distinguish synthetic admission checks, trained component outputs and
full requests when citing them.

- [JiT-World, Silero, service checks and graph grouping](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L34-L42)
- [IndexTTS 2.5, Granite embeddings, Ming-Image and Clef-2](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L74-L107)
- [Retained outputs, header counts, forecast errors and Piper](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L108-L166)
- [Hybrid and audio fixtures, Whisper, Magenta, zero reserves, cancellation and DeFormer](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L167-L249)
- [CPU digests, MoE and slot reuse, first visible text and replacement](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L250-L367)
- [Alternating Windows runs, image, video and 3D](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L368-L439)
- [Vision and mesh, Hunyuan3D, Clef-2, Qwen4, CSM, Idol, Fish, CoLa3D and LongCat](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L440-L605)
- [Catalog refresh, SAM 3, Kyutai, BiRefNet, CPU refusals and GGUF previews](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L606-L757)
- [Follow-up accounting, 136 paths and 18 GiB projection controls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L758-L818)
- [Kim Vocal, Cohere, batch ASR, MusicGen, Stable Audio, AudioGen and speech](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L819-L919)
- [PixVid and AuraFlow lifetime](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L920-L962)
- [FastFrames-S and L, decoder history and component loads](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L963-L1033)
- [Haru, restore, RVC, other audio and SD 1.5](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L1034-L1080)
- [DINOv2/v3, speaker packs and DA3 comparison](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/VERIFICATION.md#L1081-L1159)
