# Local memory verification, 2026-12-26

On Windows, the [offline campaign](README.md) used .NET 10, an i7-9700K and existing weights on E:. The comparison
used CLI builds from `639a1ceb6` and the Auto memory worktree. Other jobs were active. The architecture summary includes results from
[CUDA checks](CUDA.md), which record the hardware and placement for those runs.

## Architecture coverage on December 28 UTC

Pick one complete local checkpoint per architecture across all modalities. Prefer the smallest supported package with its required sidecars. Identify the architecture from GGUF metadata or the package configuration and confirm the engine route. Count copies, sizes, fine-tunes and quantizations once when they run the same graph. Keep distinct graphs separate even if they share a catalog name. Repeat a covered architecture only for a specific regression, placement or hardware check.

The [earlier runs by architecture](ARCHITECTURES.md) add production evidence from other releases. Together the two records have real outputs in **all 16 modalities**. This does not mean every architecture is covered or that this branch ran every modality. Check [missing results and unverified paths](ARCHITECTURES.md#unresolved-outputs-or-execution-choices) before scheduling another job.

The following counts cover **campaign executions** across revisions only. The [initial CLI records](COVERAGE.csv) and [follow-ups](FOLLOWUP.csv) give 70 keys with a completed observation. Grouping the keys as described below leaves 54 representatives with output. [SDXL on the 4090](CUDA.md#sdxl-and-depth-on-the-linux-gpu-host) and [Maxwell on CPU](#maxwell-cpu-baseline-on-december-28-utc) add two outside those CSV successes. The 56 representatives span 11 modalities in these records. A direct call to the Embedding service exercised a twelfth modality with the same Granite decoder already counted under Text. The separate recorded JiT-World run below covers sampling and decode from saved conditioning. Output alone establishes neither numerical parity nor coverage on every device. The 324 catalog keys include missing packages and can also hide multiple architectures, so there is no reliable percentage yet.

| Modality | Campaign representatives with output | Campaign gaps and limits |
|---|---|---|
| Decision | — | Clef, Clef-2 and Nemotron fixtures. The [production Clef-2 GGUF head and tokenizer](#clef-2-gguf-opening-on-december-28) ran separately. No new full trunk run here. |
| Embedding | [Granite via the CPU service](#decoder-embeddings-on-december-28-utc) | Same decoder as Text. The Qwen3-Embedding HF component ran separately. A trained GGUF embedding checkpoint remains unverified. |
| Fx | `demucs`, `kim-vocal-2`, `resemble-enhance`, `voice-isolator`, `voice-isolator-realtime` | The realtime isolator is causal. DeFormer S timed out. |
| Image | `sd15`, `sdxl` | SDXL failed on the 3060. Klein has prior output only. |
| LiveMusic | — | The installed Magenta RT3 still needs a new memory measurement through the first audible frame. A one-frame stream returns lookahead silence. |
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

[JiT-World recording comparison](https://github.com/HartsyAI/HartsyInference/pull/2060) ran seven blocks at 832 × 480 on an RTX 3060, starting with saved text and controls. The baseline and host-cache candidate matched all seven final latents and 119 RGB frames. Sampling, decoding and writing RGB took 8,492.000 and 6,737.325 seconds respectively. Sampled GPU peaks reached 10,072 and 10,210 MiB. This is prior architecture output from a separate PR. It excludes setup, text encoding and MP4 encoding. It supplies no cold host peak for the Auto branch. The local SDK input inventory includes 13 merged model shards, 14 text shards, both VAEs and the tokenizer files. These files alone do not establish end-to-end execution.

The [Silero VAD check](../../tests/HartsyInference.Audio.Tests/Wake/SileroVadRealWeightsTests.cs) ran the installed 16 kHz speech detector on CPU. Set `HARTSY_SILERO_WAKE_ROOT` to the directory containing `vad/silero_vad_16k.safetensors`. On eight synthetic 512-sample windows the probabilities ranged from 0.0016697817 to 0.0082909195. Reset reproduced all eight values exactly. Native buffers above baseline held 1,239,556 bytes after opening and 1,274,988 after scoring. Both mapped and native counters returned to baseline on disposal. These are snapshots of the detector, excluding the rest of the wake-word pipeline. This auxiliary check does not change the CLI totals.

The December 28 offline follow-up on the pre-transport build ran 174 checks across five modalities before the direct Embedding run below. Decision contributed 37, Embedding 5 injected service checks, World 103, Restore 22 and LiveMusic 7. These tests do not change the table counts. The [Magenta case](README.md) uses two 40 ms frames. It checks for exact lookahead silence followed by nonconstant PCM on each channel. The installed Magenta and Nemotron packages require more RAM than was available during a concurrent disk benchmark.

At `aa6b3d254`, `DecoderEmbeddingMemoryTests` covers the CPU decoder route. Before the change, synthetic Llama and Granite MoE inputs failed at the QKV projection because the CPU matmul received Q8_0. Both completed after loading the profiled CPU representation. Live owned tensor bytes matched the header inventory for tied Llama, separate-head Llama and stacked Granite. Unloading released the tracked copies. A warm call needs no new weight allocation. Each string still needs its own KV and prefill check after tokenization. Preview gives a weight minimum and cannot certify a hard full-request limit. GPU and unprofiled decoder loaders are unchanged. The focused Windows run passed 64 tests with one opt-in DINOv3 case skipped.

To reproduce the grouping for this snapshot, start with one completed result per CLI key and exclude the two Nanbeige cases pending visible output. Count Whisper, Distil-Whisper and the LocalAgreement wrapper together. Both Cohere sizes already use one CLI key. Among the 25 Vision keys, count nine BiRefNet results as two generations, four DA3 results as any-view and single-view, and four DepthPro2 sizes as one. See the [BiRefNet](../../src/HartsyInference.Engine/Registry/BiRefNetCatalog.cs) and [DA3](../../src/HartsyInference.Engine/Registry/Da3Catalog.cs) definitions. Preserve the original device, variant, failure and timing records for diagnosis. The open checks above are examples. Reconcile new local packages against the inventory before scheduling another run.

### Maxwell CPU baseline on December 28 UTC

At `26ff367e2`, before the CPU projection changes, the offline Windows CLI used the local `maxwell_moe` directory with [Maxwell-V1.0-Flash FP8](../../src/HartsyInference.Engine/Registry/MaxwellCatalog.cs). The header inventory recorded 66,841 tensors in a 38,588,885,068-byte safetensors file. Both attempts used two logical processors, greedy decoding, thinking disabled and an eight-token output budget. The CLI warned that this loader had no RAM or VRAM admission check.

| External working-set limit | Initial free RAM / commit | Minimum free RAM / commit | Sampled peak working set / private bytes | Outcome |
|---|---|---|---|---|
| None added | 20.13 / 32.95 GiB | 7.98 / 31.30 GiB | 16,630,951,936 / 378,335,232 | The guard stopped the worker at 451.734 s when free RAM fell below 8 GiB. Exit 125. |
| 9 GiB | 23.63 / 37.50 GiB | 13.32 / 34.58 GiB | 9,663,750,144 / 1,987,317,760 | The CLI saved the expected single digit `4`, reported `stop` and exited 0 in 123.500 s. |

Both attempts had an 8 GiB private-memory guard and a 10 GiB free-commit floor. The first had 3,565 samples with a longest gap of 234 ms. The second had 987 samples with a longest gap of 156 ms. Windows confirmed the second worker's 9 GiB limit before it resumed. Its observed working set reached 72 KiB above that setting. The CLI reported 29 input tokens, one output token and 100,207 ms to first token. This verifies a short reply under external OS control. The engine did not enforce the limit. The different starting conditions and possible file-cache reuse prevent a speed comparison. No reference logits were checked.

The subsequent CPU projection changes apply to the release's plain BF16 head. For one row the old cast alone was 1,644,167,168 bytes. The new 8,192-row slice widens 67,108,864 bytes. Its native output is 32,768 bytes. The copied hidden input takes 8,192 bytes, and the managed and adapter logits each take 802,816 bytes. The resulting 68,755,456-byte private minimum matched the real header preview. The forecast listed 822,083,584 mapped bytes separately and returned Unknown for the full job. A scaled FP8 head instead requires the full F32 matrix during CPU projection. Its F32 block grid is validated before slot replacement.

Fixture checks compare tiled F16 and BF16 results bit for bit with a full projection, including a short final slice. They cover a failing second tile and lease release, dense and sparse cache growth, reset, batch output and invalid headers. The first busy-machine preflight launched no worker. The later completed comparison follows.

### Maxwell CPU alternating comparison on December 28 UTC

Main `f0f702850` and branch `98833146f` ran in fresh Windows CLI processes with .NET 10 Release builds and 257 matching PTX files. Each used the local 38,588,885,068-byte Maxwell-V1.0-Flash FP8 checkpoint, logical processors 4 and 6, 29 input tokens and an eight-token greedy budget with thinking disabled. CUDA was hidden. Windows applied the same external 9 GiB working-set limit and 8 GiB private commit limit to both builds. All four replies matched the expected single byte `4` and ended with `stop`. One output token gives no sustained decode rate.

| Arm | Initial free RAM / commit GiB | Minimum free RAM / commit GiB | Peak working set B | Job peak private B | Sampled private B | First token s | Wall s | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Main 1 | 23.95 / 34.69 | 13.65 / 32.40 | 9,663,750,144 | 1,984,241,664 | 1,984,204,800 | 529.193 | 570.641 | 193.578 |
| Branch 1 | 23.28 / 34.38 | 13.76 / 33.63 | 9,663,750,144 | 419,299,328 | 419,254,272 | 525.218 | 602.532 | 195.078 |
| Main 2 | 23.85 / 35.02 | 13.63 / 32.40 | 9,663,750,144 | 1,986,859,008 | 1,986,854,912 | 482.456 | 526.016 | 193.281 |
| Branch 2 | 24.04 / 35.15 | 12.10 / 31.80 | 9,663,750,144 | 419,311,616 | 419,278,848 | 421.802 | 512.328 | 197.812 |

The Windows job peak fell by 1,492.45 and 1,494.93 MiB (78.9% in each pair). The projection-only calculation predicted 1,503.97 MiB saved. Process peaks include the surrounding allocations and saved 11.52 and 9.04 MiB less. Both builds reached the working-set ceiling with mapped pages. The host forecast remains a lower bound. Sampling targeted 120 ms with a maximum gap of 141 ms.

Wall time increased by 31.891 seconds in the first pair and decreased by 13.688 seconds in the second. File caches stayed intact. Other disk activity resumed after the quiet preflight and an unrelated test process was visible toward the end of the last run. The job counters do not reliably measure mapped reads. These comparisons establish a private memory saving and output agreement on this input. They do not establish a speedup.

### IndexTTS 2.5 on December 28 UTC

[The CPU CLI run](FOLLOWUP.csv#L63) used the local 2.5 package with CAM++ conditioning and S2Mel, a [separate route](../../src/HartsyInference.Engine/Audio/Tts/TtsCatalog.cs) from IndexTTS 1.5. With the `dbfa28ae3` build, seed 42 and the neutral WAV fixture, it completed in 262,702 ms on two logical processors under concurrent load. The process started with 20,601,413,632 bytes of available RAM and 37,949,206,528 bytes of commit room. Peak working set reached 10,380,529,664 bytes under the 10 GiB guard. Sampled private bytes peaked at 8,724,787,200 across 1,073 samples, with a longest gap of 1,089 ms.

The output contained 20,992 mono PCM16 samples at 22,050 Hz. Of those, 13,873 were nonzero, with a range of −6,231 to 8,291. PCM SHA-256 was `204650eff1a5f8efdd7a9525d2167a312698f2810174f068d3eb2dfb9dee4dde`. The offline run warned that WeText grammars were missing and used approximate English normalization. This establishes synthesis with that fallback. It leaves upstream normalization, intelligibility, speaker similarity and the 2.0 conditioner unverified.

### Decoder embeddings on December 28 UTC

The CPU embedding service ran the local `granite-3.0-1b-a400m-instruct-Q4_K_M.gguf` with the decoder changes in `08be3805c`. The header reported `granitemoe` and 242 tensors. Two strings totaling six tokens produced distinct 1,024-element vectors. Both L2 norms were within 0.00000002 of one and both SHA-256 digests matched on reuse. The calls took 11,686 ms cold and 2,607 ms warm with one logical processor at idle priority under concurrent load. This is a functional check of a general decoder, with no claim about retrieval quality.

A separate CPU service forecast for the same file gave 5,536,493,568 owned bytes and 821,845,024 mapped bytes. The native and mapped counters matched those figures after each call and returned to zero on engine disposal. The process started with 19,527 MiB of free RAM and 35,466 MiB of commit room. Peak working set was 6,488,244,224 bytes, including mapped pages. The largest private reading was 5,604,261,888 bytes across 38 samples, with up to 750 ms between samples. This exceeded the owned weight inventory by 64.6 MiB. The forecast covers weights alone. The private readings also include runtime and inference allocations and can miss short peaks. The worker stayed below its 7 GiB process guard.

## Ming-Image encoder admission on December 28

All three files in an alternate local layout matched the SHA-256 entries in `MingImageManifest`. They are the 0.2 Design INT8 ConvRot DiT (6,175,239,953 bytes), 0.2 Ling-mini-2.0 W4A8 encoder (12,813,574,339 bytes) and BF16 VAE (253,816,696 bytes). The default catalog lookup had missed these paths. Use the same three explicit paths for preview and generation, as in the [client guide](../../docs/MULTI_GPU.md).

The physical and commit checks share the following lower bound. The loader measures the actual mapped source again and reserves the conversion before the first expert is decoded.

| Ling storage | Bytes | Lifetime |
|---|---:|---|
| Mapped tensor payload | 12,813,366,091 | Borrowed for the encoder lifetime. Excludes container overhead. |
| Decoded weight grids | 15,300,820,992 | 38 grouped matrices from 7,650,410,496 packed bytes. The expert slices share the grids. |
| F32 transformer copies | 1,368,317,952 | Includes the embedding table, norms, named routers and connector biases. |
| Projectors and query tokens | 126,934,016 | Includes both the BF16 conversion and the retained managed query array. |
| **Private minimum** | **16,796,072,960** | Remains after device weights are freed. A matching warm encoder needs no second conversion. |

On Windows, CPU selection, 1280×720, an offline CLI preview and a one-step image request both refused a 16,796,072,959-byte cap. Both named the Ling conversion, the same private minimum and the one-byte deficit. With both component overrides, the request skipped the default asset prompts. The worker exited in 0.485 s with a sampled private peak of 34,152,448 bytes at 50 ms polling. This exercises refusal only. It does not measure the complete peak or assert that CPU execution supports these quants. The table excludes tokenizer internals, optional fusion buffers, prompt work, device allocations, the DiT and VAE. At the minimum the fixture still reports unknown. See [earlier RTX 4090 renders](ARCHITECTURES.md#local-candidates-with-previous-real-outputs) for independent architecture evidence.

## Clef-2 GGUF opening on December 28

The local `Clef-2-Q4_K_M.gguf` header declares `clef2`, 1,042 tensors and a 33,014,210,912-byte file. The CUDA-format forecast uses the checkpoint's own SSM dimensions. Its decision head retains 436,703,236 bytes of F32 tensors. QKV assembly now needs only the destination and one temporary piece alongside previously joined tensors. The largest private phase including trunk preparation is projected at 4,516,140,036 bytes. The conservative mapped-weight admission rule raises the physical RAM requirement to 42,469,814,167 bytes. The file mapping does not consume that much commit. These are planning values. The mapped working set, CUDA workspace, pinned cache growth and full decision peak remain unmeasured.

The production GGUF head on saved hidden rows matched the previous worst absolute logit difference of 0.00648 against the reference (455 tokens, three questions). All 454 tokenizer cases matched. Neither test ran the trunk. The tiny GGUF suite compares the native allocations with the profile, injects a failed K projection, checks packed CPU refusal and loses one byte of commit between admission and opening twice. Earlier [full GPU runs](https://github.com/HartsyAI/HartsyInference/pull/1884) used a different revision.

## Retained output checks on December 27

After the FastFrames changes, a separate check reopened all 276 outputs from the 227 completed observations in the local `raid-runs` directory. These are earlier runs across multiple builds, including repeats and controls. They are not 227 distinct models. Long Windows paths required the extended path prefix. None of the listed files was missing.

| Output | Files | Check |
|---|---:|---|
| WAV | 119 | Decoded samples were finite and non-silent. |
| PNG | 78 | Every file decoded. The abstract portrait BiRefNet matte was uniformly zero as recorded below. |
| Text | 61 | Nonempty UTF-8 after trimming whitespace. |
| NumPy | 12 | Nonempty arrays with finite values. |
| GLB | 3 | Each mesh had 30 finite positions and 56 nondegenerate triangles. All indices were in range. The Mini position and index bytes matched across two runs. |
| PLY | 3 | Each file contained 32,768 points with 17 finite attributes. The binary vertex payloads matched across all three runs. |

These checks can detect missing or malformed results. They cannot establish prompt fidelity, speech quality or a successful full video generation.

## Inventory and previews

The inventory included 8,405 paths representing 7,674 physical files, including fixtures, aliases, model components
and caches. The engine readers parsed 7,119 headers, including 119 GGUF files and 144 safetensors files with other
extensions. Another 499 files lacked a recognized layout, including 495 `.bin` files (voice data and reference
buffers among them) and four Python environment `.pth` files. A further 56 named safetensors failed the strict
reader. These included empty files, build artifacts and a SpectroStream state header with non-object metadata. A
reader failure is insufficient evidence of a corrupt model.

Across three roots (`HartsyInference`, `SwarmUI` and their parent), each scan queried 304 entries and 21 additional
variants in 16 modalities. There were 303 distinct IDs because two text entries use `qwen35`, one with a vision
projector. Of 975 root-specific results, 877 were unresolved, 8 had missing assets, 35 resolved without estimation,
and 31 returned an estimate for 26 distinct IDs. Another 24 had unsupported estimates, including 23 missing mesh
profiles and one FastFrames-S PyTorch checkpoint. Explicit paths can still work when catalog discovery misses a
package.

A separate 112-row manifest covered catalog paths, relocated candidates found by unique primary filename, explicit
CLI cases and hybrid GGUF headers including fixtures. CPU assessment returned 7 Resident, 6 Infeasible and 61
Unknown results. The other 38 only checked path resolution. Of the Unknown results, 58 lacked CPU capacity telemetry
and three lacked a mesh profile. Using assumed defaults during simultaneous jobs, Qwen3.5 0.8B Q4_K_M passed a 5.03
GiB CPU conversion forecast against 6.75 GiB available. The 4B Q8_0 checkpoint exceeded the available commit budget
(22.03 GiB required and 19.09 GiB available). The Qwen4 35B split checkpoint returned Unknown.

### Piper voice inventories on December 27

The Windows .NET 10 CLI on the speech admission change (`99249412e` source) inspected two existing local
`en_US-joe-medium` installations offline. The request used `memory plan --modality speech -m piper --voice en_US-joe-medium --backend cpu --multi-gpu off --retention unload --json`. Each installation used its own models root and matching voice configuration.

| Format | Mapped bytes | Private source bytes | Owned initializers | Private load minimum | Available RAM | Available commit |
|---|---:|---:|---:|---:|---:|---:|
| Native ONNX | 0 | 63,221,984 | 62,601,900 | 125,823,884 | 14,793,351,168 | 34,341,404,672 |
| Converted F32 safetensors | 62,640,018 | 0 | 0 | 0 | 13,642,850,304 | 32,982,556,672 |

The native loader keeps the full file buffer while copying floating-point initializers. The converted loader borrows
mapped storage. Its zero private weight minimum excludes page residency, phonemization, conversions and synthesis
scratch. Both previews returned `Unknown` (exit 3). These are checkpoint inventories, with no synthesis or measured
peak in this comparison. They do not increase the executed model count.

A separate seeded CPU synthesis with the converted package at `0d6550b75` used `--retention unload --multi-gpu off`.
It started with 19,813,945,344 bytes of RAM and 41,666,584,576 bytes of commit available. The worker took 4,217 ms
and peaked at 145,907,712 bytes of working set. The 15,872 mono PCM16 samples at 22,050 Hz matched both earlier
seeded runs byte for byte (PCM SHA-256 `3adb52bca5bb89be1dd6411291ce345eba583c38ab17fdf037d2f5b192a14cc0`).
The worker exited after synthesis, so this run does not measure warm reuse or prove immediate release in a persistent server.

### Hybrid and audio memory fixtures on December 27

The CPU Qwen35 dense and MoE fixtures each contain one recurrent layer and one attention layer. The KV descriptors held zero host bytes before the first call. Two tokens materialized 4,096 bytes for 32 rows of K and V on the attention layer. The recurrent layer did not allocate K or V. Its state tensors appeared alongside the original state arrays. Mixed F16 and F32 projector fixtures measured the bytes held by owned tensors during splitting and after teardown. The eager projector follows the trunk upload. Its split scratch is gone before the first token.

With a 9,000-token prompt, a simulated CUDA device that supports F16 KV accepts exactly 9,216 rows at 32,768 bytes each. The F32 variant requires another 288 MiB per copy and fails on that same budget. The Vulkan case stays F32. A small CPU generation separately checks the projected cache precision against the actual dtype and capacity reported for the loaded model. No physical GPU or full-size Qwen3.6 execution is implied.

The opt-in text RAM sweep skips the selected path, named deployments, scheduler slots, outstanding leases and explicit keep requests. Tests exercise lock contention, cancellation while acquiring secondary device gates, a free reading rising to the exact threshold, and a warm keep request followed by explicit unload. The CPU loader releases an idle mixed-attention model and can reuse its slot.

A refused warm keep request blocked a later 99,572-byte CPU plan by preserving 24,576 bytes of fused copies. The first fix at `c546d4a18` covered that sequence. Two further cases failed on that build. A cold hybrid refusal left the requested policy on the load plan and a scheduler refusal pinned an existing slot. At `b1a233b23` the slot records a generation's retention after successful completion while it still owns the lock or lease. Both regressions passed in a 47-test focused run. The tests also verify that a successful keep survives a later refusal.

Model-free Vulkan cases exercise the heap ceiling, the combined physical limit, Windows commit, optional cast retention and reuse. A one-byte deficit in the shared pool refuses the plan even if each component alone would fit. These cases use simulated devices. They provide no hardware peak or throughput measurement.

CPU SenseNova Loop tests use three physical layers visited twice. Each attention visit allocates its own KV, and four linear visits allocate state. The tests compare the forecast with the distinct native weight allocations for both two and four residual streams, reset the model, compare logits and verify disposal. A separate tiny generation checks cold and warm admission. Invalid streams, overflowing loop counts and conflicting recurrent masks fail during header inspection. CPU tests also check separate and tied half-precision heads, widened trunk projections and a decode peak after cache growth. The simulated Vulkan tests cover output scales in either descriptor order.

The CPU AudioGen Medium fixture uses one second of audio and guidance 1. Its 53 decoder rows require 31,260,672 bytes for K and V across 48 layers. The largest F16 decoder projection needs a 37,748,736-byte F32 copy. This is a lower bound. The fixture also changes headers between admission and load and verifies release after failure. Legacy PyTorch metadata is parsed from the mapping. The small-table test allocates less than 2 MiB of managed data with a 12 MiB file. These tests do not establish successful full-size AudioGen inference.

### Whisper leases and batch reuse

A model-free lease test supplies 30 bytes of host conversion and 10 bytes of decode storage. The cold open refused 29 bytes and succeeded at 30. Plain and timed lease calls refused 9 and succeeded at 10. After unpinning, the batch preview and execution still required 10 bytes and used the existing runner. No host or commit claim remained after each call. The follow-up CPU decoder fixture has two layers, eight channels, nine encoder rows and twelve text positions. Each of the plain and alignment passes claimed 2,688 bytes. Native allocation increased by 1,152 bytes during cross-attention setup. The remaining 1,536 bytes appeared on the first append, when the self-attention claim retired. A second token did not grow the caches. Both passes released all cache storage. Injected cancellation, failed projection and failed append tests returned to the native baseline. A competing admission could use the full test budget between passes, and the next pass had to reacquire its allocation.

A missing first-open inventory initially left the CPU callback unset. A new regression test reproduced zero claimed bytes for a ten-byte cache. With the fix, both plain and timed calls refuse nine bytes and run with ten. A simulated CUDA runner keeps the cold conversion on the host and the decoder on the device. Its lease rejects nine free device bytes and accepts ten without probing host RAM. During a simulated batch, the first pass used the original 75-byte claim covering 60 bytes of weights, ten of decoder state and five of headroom. After publication only five stayed pending. A second pass rejected 14 free bytes and accepted 15 after a simulated pool trim. The lease tests also check that a competing reservation can use the full cache budget between passes. A proxy with the CUDA allocation order published 2,688 bytes before allocation and zero after all cross and self buffers appeared. These are model-free tests. They do not measure GPU memory.

The tiny file-backed Whisper tests load F16 and F32 weights and check the native and mapped counters immediately on disposal. Loading a checkpoint with a missing late tensor or an invalid tokenizer also restores the counters without a forced collection.

Separate local folder fixtures compared the selected name and geometry with the loader for a miniature custom checkpoint. These checks do not establish an end-to-end peak for a production Whisper model.

### Magenta RT3 stream open

The base **synthetic** tensor inventory needs 8,930,746,368 private bytes for F32 depthformer projections. Vectors and the three host lookup tables borrow F32 storage. The all-BF16 case keeps projection width and widens the other tensors, reaching 4,760,693,592 private bytes. Preload candidates are 8,933,182,296 and 4,467,809,112 bytes respectively, excluding the host tables. These counts exclude SpectroStream. They are layout calculations, not measurements of the installed checkpoint.

On the tiny CPU fixtures the native byte deltas for depthformer copies, all decoder convolutions, retained codebooks, distance weights and stream histories matched the inventory. A one-byte shortfall blocks the cold open or the second stream. The warm test preserves the first stream and charges just the new state. The decoder drops its mapping after conversion. Injected faults cover partial codebook conversion, filling causal histories and transposed tails, interrupted upload and cancelled publication beside an unrelated resident weight. The assertions check disposal without relying on a later collection.

A Windows CPU run of the tiny service fixture at `2f3c7d649` compared the forecast with the engine's live native and mapping counters. The test opened two sessions simultaneously without generating frames. Both sessions used the same trunk. The decoder file was no longer mapped after conversion.

| State | Predicted private tensor bytes | Measured native bytes above baseline | Mapped bytes above baseline |
|---|---:|---:|---:|
| One open session | 271,336 + 13,420 | 284,756 | 144,768 |
| Two open sessions | 271,336 + 26,840 | 298,176 | 144,768 |
| Engine disposed | 0 | 0 | 0 |

The CUDA and Vulkan implementations of `Fill` write the new histories through the host pointer. Every backend therefore charges those host bytes, including on a second opening. GPU plans also reserve space for the histories when processing starts. That reserve is separate from the observed native allocations. Set `MAGENTA_RT3_DIR` to the local base directory and run the opt-in `InstalledColdAndConcurrentOpenOwnExactlyOneTrunkAndTwoHistories` integration test to compare the same counters on the installed model.

A simulated device with 60 bytes free, 28 bytes of preload headroom, 64 bytes of weights and 16 bytes of required histories admits 32 bytes of preload. The second stream reserves another 16 bytes on the device. A reading of 15 then rejects it. Separate tests distinguish missing telemetry from zero and recheck competing claims before uploading. These checks cover opening a stream. Full-size CPU and GPU openings, individual frames, text conditioning, output buffers and first-frame latency remain unverified.

### Magenta RT3 first frame

The installed checkpoint's CPU CLI forecast has 9,682,857,328 bytes of source files, 9,086,067,464 private weight bytes and 4,878,176 more bytes per open stream. The first frame separately requires 38,191,104 bytes for retained F32 keys and values across the encoder, temporal, cross and depth windows. The CLI returned `Unknown` because transient workspace, text style and waveform memory remain unbounded by this check. This is header evidence only.

On the tiny CPU fixture the additional 5,632 bytes predicted per stream matched the increase in live native bytes on each of two streams. The previous lease started generating even with a one-byte shortfall. The new check refused the same call, preserving the output sentinel, frame count and pending claims. At the exact budget a two-frame call matched two one-frame calls. The next frame reused the windows without probing again. Injected Vulkan commit pressure and cancellation released the combined host, commit and device claims. Simulated CUDA device pressure refused activation without asking for a second host copy.

Seven of eight initial failure cases failed against the prior runtime. The interrupted logit projection alone retained 200 bytes after the call. Tests now interrupt encoder, cross and depth writes, prefill, projection, normalization, both residual writes and pin refresh. A corrected argument or an admission refusal can be retried. A failure after generation starts requires a new stream. Direct rotary allocation failure remains untested.

On the RTX 3060, driver 610.88, the tiny service test generated four frames in two calls with an activation sweep between calls. The first-frame plan charged 18,944 device bytes on both CUDA and Vulkan, with 0 and 5,632 additional host bytes respectively. The Vulkan session refused with zero host room and then resumed with the exact host budget. The maximum PCM difference from CPU was zero on CUDA and 3.05 × 10⁻⁵ on Vulkan. A separate eight-frame direct session matched every greedy code with the same maximum differences. These numbers are output checks and projected storage. No device peak was measured by these tests. All six Vulkan cast ownership checks passed, including three on the physical device.

### Zero recipe reserves

Three regressions reproduced the refusal of an explicit zero memory reserve on an SD 1.5 CPU header, an unprofiled GPU and a component placement. With the corrected interpretation, the 16 mandatory CPU bytes still require physical RAM and commit. A zero limit, a positive server reserve or a prohibition on CPU or storage use still constrains admission. The GPU telemetry checks distinguish zero available bytes from a missing reading.

### Load and cancellation failures on December 28 UTC

With the `e538ebda8` runtime, failing the second Q4_1 conversion left 32,896 native bytes in the synthetic Phi-3 load on both the ordinary CPU and tensor-parallel paths. A short fused QKV left 36,992 or 41,088 bytes after a failed split. A successful tensor-parallel load and dispose left the 12,288-byte parent after releasing its three views. At `381b50e6a`, [the five tests](../../tests/HartsyInference.Engine.Tests/Placement/GgufConversionLifetimeTests.cs) retained strong references and measured zero remaining bytes for those conversions without waiting for collection.

Four later failures occurred after checkpoint preparation or inside projection fusion. With the ordinary decoder at `ed05bb0f5`, a missing final norm left 32,896 bytes from widening the Q8_0 embedding. Rejecting the tokenizer after both row fusions left 24,576 bytes. Failing the gate/up allocation left 8,192 bytes from QKV. Interrupting a source read left the 512-byte partial destination. The [expanded tests](../../tests/HartsyInference.Engine.Tests/Placement/GgufConversionLifetimeTests.cs) now observe zero live private bytes for each failure. They also check that borrowed inputs remain usable and that incompatible projections fail before materialization. These measurements cover failed loads, excluding the lifetime of successful loads retained by a pipeline.

On two simulated CPU ranks at `8ed41c06f`, allocation faults exposed unclosed forward temporaries both with and without per-head QK normalization, plus an unclosed logits output. The [expanded rank tests](../../tests/HartsyInference.Engine.Tests/Placement/TensorParallelLoadTests.cs) now fail each observed tensor creation and first host write in turn. Each successful construction receives one disposal, a failed stack step leaves the cache lengths at zero, and projecting logits preserves the input. This covers cleanup on the CPU backend. Device execution and asynchronous failure recovery need separate checks.

The [partition tests](../../tests/HartsyInference.Engine.Tests/Placement/TensorParallelLoadTests.cs) also cover malformed slice geometry, rank copies, temporary F32 weights and failed residual or final normalization writes. Failed forwards discard the caches because individual layers can have appended data. Five [Kimi load cases](../../tests/HartsyInference.LLM.Tests/Kimi/KimiK31ShardedLoadTests.cs) reproduced unreleased rank slices or fused projections. The revised CPU tests exercise two and four virtual ranks.

Three lease cases caught cancellation during load or stream construction before publication. In the tiny Magenta fixture, rejecting the second codebook or cancelling its picker previously left 160 native bytes after session disposal. Both deltas fell to zero. A simulated device checked state retention across another stream's sweep, host paging and partial pin failure. See the [physical CUDA comparison](CUDA.md#active-stream-cleanup-and-kimi-rank-loading). All 244 focused checks passed at `381b50e6a` across Engine, LLM and Audio.

### DeFormer host admission

With the Windows .NET 10 CLI at `9c27a40bc` and `8f3b9cb8d`, two unsigned synthetic safetensors headers with the expected tensor count, embedding width and file length reached the CPU preview. These were sparse files with no real payload. Both returned `Unknown` (exit 3). A malformed original-format file also returned `Unknown`, with no inventory and no local path in the reason.

| Variant | Synthetic mapped bytes | Minimum CPU forward bytes in CLI | Minimum host forward bytes with a simulated GPU |
|---|---:|---:|---:|
| S | 184,081,160 | 1,347,670,272 | 1,314,885,888 |
| M | 609,997,256 | 1,959,526,656 | 1,828,823,040 |

`DeFormerMemoryTests` checks the larger of bottleneck projection, upsampling and known host attention allocations. CPU attention includes the first 8,004 paired rows, both skips and the twelve slot maps. For decoded input, the host projection adds 100 bytes per stereo frame for blending. The separate encoding check counts the twelve FP32 stereo stems, their PCM16 WAVs and the last writer's interleaving buffers. For 50 million frames, encoding sets the larger minimum. The local array API skips encoding.

Model-free tests check one-byte RAM or commit deficits, a changed file, reuse with a different clip length and reservation release. Archive and mapped-file tests change the directory entry after opening the source. The loader consumes the same file that was inspected. Planar WAV tests compare the returned bytes to the streaming writer and measure managed allocation on the encoding thread. These checks do not verify a real checkpoint digest, output quality, device allocation or end-to-end peak memory.

## CPU execution

With two logical processors exposed to .NET, each run started a new CLI process. SHA-256 digests of the listed
outputs matched between builds. Measurements below are sampled branch process peaks in MiB. The 200 ms sampling
interval can miss short-lived allocations.

| Model | Output compared | Working set | Private bytes |
|---|---|---:|---:|
| YOLO11n | Detector text on the shapes fixture | 100 | 56 |
| Universal Brain Base | Both arrays from an 8 s, two-channel EEG fixture | 470 | 164 |
| Kokoro 82M | WAV with af_heart | 758 | 409 |
| Whisper Base | Transcript of the 3 s offline Voice Isolator fixture | 412 | 97 |
| Depth Anything V2 Small | Depth PNG on the shapes fixture | 385 | 484 |
| Depth Pro 2 Small | Depth PNG | 250 | 116 |
| DA3 Small | Both PNGs | 590 | 457 |
| DA3 Base | Both PNGs | 1,301 | 886 |
| RMBG | PNG | 2,236 | 2,037 |
| BiRefNet Lite | Both PNGs | 3,419 | 3,220 |

YOLO11 needed the explicit detector selector `yolo-yolo11n`. The default invocation selected RT-DETR and failed on a
missing key. The runner stopped a case under 2 GiB host pressure and later resumed the queue, retaining four
completed outputs. Separate missing-input and one-second timeout cases reported failure as expected.

All four `HalfPrecisionCpuRealWeightsTests` passed. The SD 1.5 VAE, SD 1.5 UNet with tanh GELU and FLUX.2 BF16 VAE
matched the stored diffusers references in `ref_tanh.safetensors`. The Wan 2.1 VAE round trip agreed between stored
weights and an F32 copy. All four Voice Isolator tests matched the stored reference on 3 s and 11 s inputs, offline
and realtime. The baseline CLI completed the realtime Voice Isolator case. Its separate offline run timed out after
240 seconds.

Additional worktree-only CLI cases used short inputs. Depth Pro 2 Base produced a depth PNG and BiRefNet v2 Lite
DIS5K produced a foreground image and matte on the same shapes fixture. Grounding DINO reported one detection on the
portrait fixture after a 110 s timeout and a successful retry. RealESRGAN x4plus enlarged a 101 by 113 fixture to a
404 by 452 PNG. Piper en_US-joe-medium returned 16,384 samples at 22,050 Hz. The two Voice Isolator variants each
returned a pair of 9,600-sample stems on the first 200 ms of the local 48 kHz speech fixture. Adding the stems
reproduced each input sample within one PCM16 unit. These cases check output shape and integrity. Kim Vocal 2 CPU
attempts reached the 90 s and 116 s limits. Neither produced a verified result.

The P3-SAM CPU integration test loaded all 513 tensors from the local Hunyuan3D Part checkpoint. It ran feature
extraction on 6,000 ellipsoid points and predicted three masks for one prompt. The Utonia integration checks passed
for checkpoint keys and RoPE buffers. The Grog3D VGGT install resolved. Interactive world and live music sessions,
complete 3D production, external parity for every model, sustained concurrent operation and workloads outside the
listed tests remain unverified. Process startup, competing builds and cold file reads make this run unsuitable for
latency comparisons.

## CPU MoE comparison

The same Granite 3.0 MoE 1B A400M Instruct Q4_K_M GGUF loaded on CPU in the baseline and worktree CLIs.
Both recognized `granitemoe` and loaded 242 tensors. With 13 prompt tokens and greedy decoding, both returned
the same eight-token completion. The worktree reported 2,779 ms model time to first token and 5.9 decode
tokens/s. The baseline reported 1,803 ms and 2.5 tokens/s. Each build ran once on a shared machine.

## Warm CPU check

The local Qwen3.5-0.8B-Q4_K_M GGUF with its adjacent F16 vision projector completed two load, reuse and unload cycles. The same 17-token prompt, greedy decoding, 12 new tokens, seed 42 and thinking disabled produced identical output hashes across all four calls. The service reported zero cached prompt tokens. The reuse was of model allocations. The placement list was empty after each unload.

| Cycle | Load state | Forecast additional host GiB | Wall ms | Prefill ms | Decode ms |
|---|---|---:|---:|---:|---:|
| 1 | Cold | 5.03 | 25,758 | 2,243 | 7,111 |
| 1 | Warm | 0.50 | 9,927 | 1,621 | 8,292 |
| 2 | Cold | 5.03 | 11,100 | 1,045 | 4,783 |
| 2 | Warm | 0.50 | 7,573 | 1,141 | 6,431 |

The forecast matched the loaded CPU mode and device. The process working set sampled after each call ranged from 4.28 to 4.30 GiB. Concurrent host activity prevents drawing a latency conclusion from this sample.

### Granite MoE CPU reuse on December 27

The same warm check ran the local Granite 3.0 1B A400M Instruct Q4_K_M on the CPU with a 12-token output ceiling. Each call stopped after eight tokens. The four completion digests matched, no prompt tokens were credited and both explicit unloads emptied the placement list. Available RAM was 14,193,276 KiB and available commit was 31,916,916 KiB at launch. The worker peaked at 6,445,158,400 working-set bytes with 5,593,485,312 sampled private bytes.

| Cycle | Load state | Additional host bytes forecast | Wall ms | Prefill ms | Decode ms |
|---|---|---:|---:|---:|---:|
| 1 | Cold | 6,899,342,512 | 8,087 | 818.40 | 824.41 |
| 1 | Warm | 541,003,920 | 1,218 | 394.28 | 816.76 |
| 2 | Cold | 6,899,342,512 | 4,787 | 647.47 | 1,097.51 |
| 2 | Warm | 541,003,920 | 1,572 | 491.85 | 1,072.81 |

The cold allowance includes 512 MiB of headroom. The 454,184,112-byte difference above observed working set is less than that allowance. The warm figure covers additional allocations while the mapped model and F32 copies remain loaded. These wall times include load and generation. Prefill duration alone does not measure end-to-end time to first token.

### First visible text on December 27

The streaming clock starts after the placement preview and stops at the first nonempty text chunk. Token decoding may buffer text, so this is user-visible latency. Each cycle opened an empty model slot, repeated the same prompt on the warm slot and explicitly unloaded it. The OS file cache was left intact. Cold host forecasts were 5,403,347,200 bytes for Qwen3.5 0.8B and 6,899,342,512 bytes for Granite MoE 1B. Forecasts on reuse cover additional allocations.

| Model | Cycle and slot | First chunk ms | Total ms | Prefill ms | Decode ms | Decode tokens/s |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5 | 1 cold | 9,193 | 12,449 | 960.38 | 3,250.81 | 3.38 |
| Qwen3.5 | 1 warm | 675 | 2,927 | 624.02 | 2,251.84 | 4.88 |
| Qwen3.5 | 2 cold | 3,543 | 5,992 | 695.79 | 2,449.25 | 4.49 |
| Qwen3.5 | 2 warm | 508 | 3,042 | 480.17 | 2,534.39 | 4.34 |
| Granite | 1 cold | 7,417 | 8,273 | 939.39 | 852.00 | 8.22 |
| Granite | 1 warm | 411 | 1,217 | 404.98 | 805.29 | 8.69 |
| Granite | 2 cold | 3,280 | 4,227 | 502.67 | 945.44 | 7.40 |
| Granite | 2 warm | 460 | 1,699 | 454.91 | 1,237.42 | 5.66 |

All eight requests matched their previewed device and mode. Qwen3.5 completed 12 tokens and Granite eight per request. Each model's four completion digests matched. No request received prompt-cache credit. Every unload left the placement list empty. The Qwen worker peaked at 4,644,884,480 working-set bytes and 3,868,733,440 sampled private bytes. Granite peaked at 6,444,638,208 and 5,593,055,232 bytes respectively. These process readings have different scopes from planned allocations including headroom.

### Alternating CPU models in one slot on December 27

The `switch-cpu` run at `aa671c6e6` alternated Granite 3.0 MoE 1B A400M Instruct Q4_K_M and Qwen3.5 0.8B Q4_K_M for two cycles with no explicit unload between requests. The process started with 22,825,541,632 bytes of physical RAM and 40,934,252,544 bytes of commit available. Each model reproduced its own greedy digest. Granite emitted eight tokens and Qwen emitted 12. No prefix tokens were credited. The loaded device and mode agreed with the preview, the loaded placement retained no provisional credit, and the final explicit unload emptied the slot list.

| Destination | Forecast host bytes | Forecast commit bytes | First visible text in ms | Elapsed ms | Decode tokens/s | Working set after completion in bytes |
|---|---:|---:|---:|---:|---:|---:|
| Granite | 6,899,342,512 | 6,077,497,488 | 7,613 | 8,851 | 5.67 | 6,439,591,936 |
| Qwen | 5,403,347,200 | 4,881,792,000 | 8,660 | 11,112 | 4.49 | 4,604,915,712 |
| Granite | 6,899,342,512 | 6,077,497,488 | 3,207 | 3,927 | 9.72 | 6,436,057,088 |
| Qwen | 5,403,347,200 | 4,881,792,000 | 3,088 | 5,466 | 4.62 | 4,599,693,312 |

The worker peaked at 6,540,795,904 working-set bytes and 5,627,850,752 sampled private bytes. Despite the successful switches, the preview counted only 704,655,360 bytes as replaceable for Granite and zero for Qwen. Granite's 24 layers have three stacks of 32 experts each, with 512 × 1,024 F32 values per expert. That accounts for 4,831,838,208 more bytes in the converted stack owners. The per-expert slices borrow those allocations. The Qwen loader also owns converted weights independently of its vision tower. Neither a working-set reading nor the full checkpoint length is a safe amount to credit.

After the ownership change, the same command started with 22,250,905,600 physical bytes and 40,738,295,808 bytes of commit available. The worker peaked at 6,540,623,872 working-set bytes and 5,660,643,328 sampled private bytes. All four requests matched the earlier device, mode, host forecast, commit forecast, token counts and output digests. The time to first visible text is measured after preview. These runs shared the machine with other jobs. The third and fourth requests were slower on replay and the timings do not establish a performance improvement.

| Destination | Old provisional bytes | Revised provisional bytes | First visible text in ms | Elapsed ms | Decode tokens/s | Working set after completion in bytes |
|---|---:|---:|---:|---:|---:|---:|
| Granite | 0 | 0 | 7,413 | 8,638 | 5.79 | 6,439,522,304 |
| Qwen | 704,655,360 | 5,536,493,568 | 8,864 | 10,713 | 5.95 | 4,604,497,920 |
| Granite | 0 | 3,007,578,112 | 4,873 | 6,651 | 3.94 | 6,439,763,968 |
| Qwen | 704,655,360 | 5,536,493,568 | 4,035 | 6,317 | 4.82 | 4,597,972,992 |

The extra Granite credit exactly matches the 72 private expert stacks. The Qwen amount excludes its separate vision projector. No loaded placement retained provisional credit. These measurements cover two specific checkpoints with enough free memory for either load. Separate model-free cases exercise refusal under hard caps.

## Alternating Windows CPU comparison on December 27

Expected identical outputs. The fresh Release builds used main `431be0949` and branch `118e005e9`. Each arm used the same local inputs and command options. We ran the seven cases in order on main, branch, main, then branch. Every case ran in a fresh CPU CLI process with downloads disabled. All 28 workers completed. The SHA-256 digests matched across all four runs per case, including both signal arrays. This compares output stability on the fixtures. It does not measure GPU performance.

| Workload | Main 1 ms | Branch 1 ms | Main 2 ms | Branch 2 ms | Sampled peak working set in MiB, same order |
|---|---:|---:|---:|---:|---|
| YOLO11n | 8,871 | 3,105 | 1,248 | 1,311 | 100 / 98 / 98 / missed |
| Universal Brain Base | 11,643 | 1,511 | 1,079 | 1,074 | 523 / 537 / 536 / 485 |
| Kokoro 82M | 15,384 | 6,392 | 6,216 | 6,974 | 752 / 764 / 759 / 760 |
| Whisper Base | 7,985 | 5,021 | 5,097 | 6,192 | 411 / 411 / 409 / 414 |
| Depth Anything V2 Small | 7,823 | 6,330 | 6,258 | 7,802 | 522 / 522 / 522 / 522 |
| Qwen3.5 0.8B Q4_K_M | 15,998 | 5,556 | 6,223 | 7,365 | 4,397 / 4,402 / 4,406 / 4,451 |
| Granite 3.0 1B A400M Instruct Q4_K_M | 10,859 | 5,776 | 6,198 | 7,174 | 6,145 / 6,156 / 6,152 / 6,148 |

The text cases used greedy sampling, seed 42 and an eight-token output limit. Qwen ran with thinking disabled. The other fixtures were the shapes image, the synthetic EEG recording, the af_heart voice and the local three-second Whisper input. Wall time includes process startup and output. No diffusion denoising steps or GPU VRAM figures apply. The 200 ms sampler saw only 3 MiB on the last YOLO11n run, too early to represent the loaded process. The first main runs were consistently slower. File cache and concurrent machine activity prevent a speed or regression claim from two repetitions.

## Offline image and video checks on December 27

With the local DA3 Small files, the CPU vision service returned identical depth values and world-to-camera matrices for the official checkpoint and Comfy repack of the same model on a synthetic 100 × 70 image. Joint inference on the original and mirrored inputs returned distinct depth arrays, each with positive finite values and a camera with positive focal lengths. Both tests took 37.0 s together. They measure consistency between releases and exercise the multi-view path. Neither compares against a calibrated scene.

Four additional CPU requests to the loopback HTTP API returned 200 for 64 × 48 synthetic inputs. DA3 Small returned depth and a camera for one image and a separate result for each of two views. Metric Large returned metric depth and preserved the supplied 60-pixel focal length. The Comfy Mono Large model returned relative depth with a source-sized validity mask and no camera. The test run took 149.0 s. The worker recorded at least 13,026,356 KiB free RAM during the run. These service and HTTP tests are separate from the CLI case counts.

The DA3 Mono Large Comfy checkpoint has 502 tensors with separate Q, K and V projections. A CPU CLI run finished in 84,849 ms and returned two 256 × 256 PNGs. It started with 12,159,606,784 bytes of physical RAM available. The process reached 2,759,688,192 working-set and 1,389,584,384 sampled private bytes. This checks execution and output dimensions. No reference depth map was compared.

The 27-layer Qwen4-35B-A3B Q8_0 image projector encoded a 256 × 256 input into 64 rows of width 2,048. The CPU comparison with the safetensors tower gave minimum cosine similarity 0.99928 and mean 0.99984 over those rows. This exercised the vision encoder without loading a 35B text trunk.

A Bernini-R 1.3B CPU forward pass compared 30 hidden blocks and the final velocity with the saved upstream reference. The worst relative block error was 2.89 × 10⁻⁶ against a 2 × 10⁻⁵ limit. The velocity error was 9.06 × 10⁻⁷. The guarded process took 104.7 seconds. This was one denoiser forward pass.

For Duo 1.0, six real Intent tokenizer checks and the adapter manifest test passed. The causal-base and distilled realization checkpoint tables both passed the three release checks against the causal-base backbone, covering all 317 LoRA mappings in each. This covers the adapter shapes and protocol. Full video generation remains unverified here.

The MovieRoll distilled T2V loader found 1,353 F32 tensors. All blocks matched the layout of block zero. The converter accepted the top-level tensors and first block, yielding all 89 expected tensors. The other blocks were checked by header. This did not execute denoising.

Six local image checks passed. They distinguished Ming-Image 0.2 Design INT8 from Z-Image Turbo INT8, converted the Ming embedder and head, and recognized MiniMax H3 Image BF16, INT8 ConvRot and W4A8. These checks cover identification and selected conversions only.

Two additional H3 Image CPU checks compared four block-zero linear projections in the local BF16 and published INT8 ConvRot files. When converting the full matrices, the largest relative scale difference was 2.14e-7. Fourteen levels differed by two steps and the rest differed by at most one. On 32 sampled rows per matrix, 14 of 1,032,192 levels differed from the rounded BF16 quotient. Both tests passed in 18.36 seconds. Available RAM stayed above 7.48 GiB. This checks quantization of that block only.

The earlier strict header scan rejected a SpectroStream encoder state with a null optional metadata map. After allowing this representation, the 1,650,941-byte file parsed with 40 F32 and BOOL tensors spanning 1,647,911 payload bytes. Truncation and other malformed metadata still fail. This is a header check only.

## Offline 3D and video conditioning on December 27

The Grog3D CPU release tests loaded all three local flow archives, checked 706 tensors in each, and disposed them between runs. The texture flow loaded in 51 seconds and exposed 32 concatenated and 32 sampled channels. Sparse structure took 85 seconds and geometry took 88 seconds. The largest absolute difference between the saved and rebuilt sparse structure RoPE tables was 4.47 × 10⁻⁷. Geometry had no saved table. Available RAM stayed above 9,791,276 KiB during the 228-second worker. This covers weight loading and conversion only.

Two LongCat conditioning checks ran on CPU with local weights and synthetic numeric inputs. The Whisper Large V3 encoder produced finite, nonconstant features with shape [75, 5, 1280] for a three-second input in 91.2 seconds. The Chinese Wav2Vec2 base encoder loaded 218 tensors and produced [64, 13, 768] states on two seconds of input. The combined worker ran for 114.5 seconds and sampled at least 7,980,400 KiB of available RAM. These checks did not compare numerical reference values or generate a video.

## Additional offline CPU checks

The worktree CLI loaded the local audio packages explicitly, using the earlier Piper and Kokoro test speech for
voice conversion and transcription. OpenVoice and RVC v2 returned non-silent mono WAVs with 16,640 samples at
22,050 Hz and 34,560 samples at 48,000 Hz, respectively. Moonshine Tiny and Moonshine Streaming Tiny both
recovered all five input words, differing in punctuation. MeloTTS English v3, PocketTTS Alba and ZipVoice Base
produced non-silent mono speech. DeFormer S and Demucs htdemucs each reached a 90 s time limit. StyleTTS2 LibriTTS
reached its 50 s limit. Timeouts alone cannot establish memory exhaustion.

The following partial checks are excluded from the completed CLI count.

- **Embedding** used the local Qwen3-Embedding 0.6B safetensors and the CPU text encoder. One token plus EOS
  returned a finite F32 hidden state with shape `[1, 2, 1024]`. The catalog embedding service expects GGUF,
  which was unavailable for this checkpoint.
- **Decision** used the RAID copy of the tiny Clef-2 fixture, including the 32-shard trunk. DecisionService
  matched both stored answers exactly across 18 numerical fields and refused the control-token case.
  The production Clef Flash and Nemotron Decision checkpoints remain unverified.
- **Restore** exercised SeedVR2 VAE padding and spatial and temporal pixel shuffling in F32 and BF16. All six
  outputs matched the CPU reference from `e78b22b28` bit for bit after the recorded input and output hashes
  were verified.
- **World** ran 24 CPU tests for SANA-WM camera conditioning, linear attention, feed-forward layers and cache
  behavior. All passed using fixtures byte-identical to the six local RAID copies. Full Restore and World
  checkpoint inference remains unverified.

## Guarded reruns

The first guarded replay of StyleTTS2 LibriTTS on Windows used the `0e1d61922` CPU build. It waited 35.6 s for 6 GiB of free RAM and 8 GiB of available commit. At launch the readings were 6.15 GiB and 14.39 GiB. At 39.6 s the runner stopped its worker because available RAM had fallen to 3.88 GiB, below the 4 GiB running floor. Available commit was still 12.31 GiB. The worker's sampled peak working set was 659 MiB. Other workloads were active. The original catalog table records its earlier timeout. This retry has no inference verdict.

## Additional vision and mesh checks

A separate CPU sweep used the checked-in 101 by 113 portrait and local model paths. Depth Pro 2 Large and Huge
both produced depth PNGs. BiRefNet 512 and Dynamic each wrote an image and matte. All six PNGs matched the source
dimensions and passed chunk checksums and decompression. The default BiRefNet reached 140 s. Matting, Lucida and
v2 DIS5K reached 128 s each. DA3 Mono Large and Metric Large reached 85 s each, with 110 pixels of focal length
supplied for Metric.

For high-resolution BiRefNet trials, the campaign waited for 16 GiB available physical memory and 17 GiB free
commit. BiRefNet Lite 2K started at 19.88 GiB and 30.12 GiB respectively. The external campaign guard stopped the
worker at 30.5 s after available physical RAM fell below 6.5 GiB. Its own peak sampled working set was 832 MiB.
The machine was shared. This is a campaign stop with no engine refusal. BiRefNet HR reached its 70 s
limit with a sampled peak working set of 3,414 MiB. All 22 Vision catalog keys with a resolved path received
an attempt, plus two manually located models. Across the 24 attempts, 15 completed, seven timed out, one
stopped under pressure and one failed at dispatch.

The `dinov3-vitl16` embedding CLI selected the CLIP loader and failed on the missing
`text_model.embeddings.token_embedding.weight` key. The same safetensors checkpoint loaded through
`Dinov3VisionEncoder` on CPU. A 32 by 32 synthetic input returned a finite F32 tensor with shape `[1, 9, 1024]`.
This isolates a dispatch issue. The standalone encoder check used no image-quality reference.

P3SAM loaded all 513 tensors and ran its CPU encoder and mask heads on 6,000 points. Feature extraction took 62.1 s. All outputs were finite and the three predicted IoU values were 0.520, 0.431 and 0.644. The points are synthetic. This verifies component execution only.

Pixal3D passed a real NAF feature comparison plus three configuration and checkpoint checks. Six TRELLIS.2
configuration and header checks passed. Five Hunyuan3D checkpoints matched three projection shapes each and
both Budget3D variants loaded 79 adapter tensors each. UniRig passed separate skeleton and skin checkpoint
checks. The direct pipeline reached its 425.3 s cap. No complete 3D output was verified by these tests.

A later Hunyuan3D Mini CPU case used the 256 by 256 shapes fixture with one flow step, grid 16 and seed 42. The worker timed out after 360 seconds without producing a GLB. Its sampled peak working set was 10,197 MiB with 6,811 MiB private. That revision had no dedicated memory estimate.

The extended Hunyuan3D Mini retry at `a3d8a8162` exposed a default CPU failure after 171.059 s. F16 activations reached an F32-only linear operation. Peak working set was 11,642,978,304 bytes and sampled private memory reached 7,805,366,272 bytes. A small double-stream and single-stream block fixture reproduced the same failure with `numerics.ditF16` enabled and passed with it disabled. Both settings passed after gating the fast path on the backend's F16 activation capability.

A fresh CPU process ran the same checkpoint and inputs with the fix. Both attempts had a 1,200 s timeout and a 7 GiB physical RAM stop floor. The fixed run launched with 21,955,690,496 bytes of RAM and 40,880,668,672 bytes of commit available. It completed in 220.831 s, with a peak working set of 11,679,838,208 bytes and 7,843,467,264 sampled private bytes. The 2,708-byte GLB had 30 finite vertex positions and 56 triangles, each with three distinct indices between 0 and 29. This verifies a low-grid CPU generation and valid geometry buffers. Visual quality, the default step count, larger grids and GPU behavior remain unverified here.

The Grog3D CPU shape encoder consumed 1,900,498 cells from the saved real input and produced 4,436 latent cells, matching the upstream count. The maximum absolute difference was 1.34 × 10⁻⁵ and relative RMS was 3.34 × 10⁻⁷. Encoding took 342.6 s. The testhost peaked at 5.43 GiB working set. This is encoder parity only. The separate Paint 2.0 worker never started because available physical memory remained below the 16 GiB campaign threshold during the 180 s admission window.

The CPU BiRefNet 512 and Dynamic tests each compared 14 stages with their local reference tensors. Preprocessing matched exactly. No pixel among 307,200 differed from its reference matte by more than one 8-bit level. Worst relative RMS differences were 7.40 × 10⁻⁶ and 1.53 × 10⁻⁵. Peak working sets were 2,632,560,640 and 2,810,712,064 bytes. These test the CPU pipeline directly and bypass Auto placement.

The Clef-2 decision head was compared against the same saved 455-token, three-question reference. The standalone safetensors head had a worst absolute logit difference of 1.79 × 10⁻⁶ and peak working set of 1,181,204,480 bytes. The Q4_K_M GGUF head had a worst difference of 6.48 × 10⁻³ and peak working set of 1,007,194,112 bytes. Both tokenizers exactly matched 454 cases and the decomposed-text check passed. These checks use saved hidden rows and omit the trunk. The JiT-World student adapter check indexed 312 modules and 624 tensors, then read and compared the first refiner query pair. It does not exercise a full world model.

The Grog3D CPU preprocessing check matched all 1,900,498 O-Voxel cells and 5,701,494 offsets against the saved 512-grid reference. Testhost peak working set was 596,910,080 bytes. The separate model inventory found 4.694 billion parameters and a largest stage of 5.03 GiB at F32 or 2.51 GiB at 16 bits. These sizes describe the weights alone. A separate structure test using the actual decoder and a fixture flow reached its 540-second timeout at low CPU priority. The testhost peaked at 553,070,592 bytes of working set. Available RAM stayed above 12 GiB. The timeout leaves decoder correctness unresolved.

Two CPU checks used the installed music model components without generating audio. The Magenta RT3 MusicCoCa tokenizer, mapping stages and discrete style tokens passed three upstream comparisons. Maximum raw, mapped and normalized embedding differences were 1.91 × 10⁻⁵, 1.03 × 10⁻⁵ and 6.85 × 10⁻⁷. Peak working set was 801,808,384 bytes. YuE2 native and Comfy adapter layouts produced identical deltas for 196 split weights and identical BF16 results on 21 merged projections from layers 0, 13 and 27. Peak working set was 955,269,120 bytes.

### Hunyuan3D shape memory

On December 27, five local F16 shape checkpoints ran through the file loader twice each in a separate .NET 10 testhost per model on Windows CPU. The first load used whatever file pages the OS already held. The second reloaded the weights after explicit disposal. The test ran no forced collection between loads. It validated every owned tensor's F32 shape and byte count. The mapped and owned columns give the header forecasts, which matched both the live mappings and the native allocation deltas exactly on both cycles. Both counters returned to baseline after every disposal.

| Shape checkpoint | F32 tensors | Mapped bytes | Private weight bytes | Load s | Dispose s | Peak testhost working set | Sampled private bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mini | 1,357 | 3,819,958,234 | 7,639,553,284 | 5.502 / 3.838 | 1.066 / 1.017 | 11,554,045,952 | 7,700,779,008 |
| Base | 1,677 | 4,928,151,562 | 9,855,866,116 | 41.139 / 5.605 | 1.581 / 1.429 | 14,876,446,720 | 9,867,616,256 |
| Fast | 1,681 | 4,930,777,530 | 9,861,117,188 | 41.261 / 5.108 | 1.522 / 1.375 | 14,884,868,096 | 9,929,031,680 |
| Multi-View | 1,677 | 4,928,151,562 | 9,855,866,116 | 41.132 / 5.136 | 1.538 / 1.510 | 14,875,774,976 | 9,871,740,928 |
| Turbo with FlashVDM | 1,677 | 5,338,187,932 | 9,819,027,716 | 83.806 / 4.835 | 1.409 / 1.384 | 14,821,736,448 | 9,833,865,216 |

The testhost numbers cover both cycles, the runtime, test adapter and allocator. A mapped byte need not be resident. Turbo keeps the main mapping, skips converting its embedded decoder, and maps the separate 407,410,402-byte FlashVDM decoder. Fast fell to 7,345,284 KiB of available RAM during the run. The guard would stop a job below 7 GiB. These figures do not establish a safe generation budget for the larger builds.

The Mini generation replay after the loader and projection changes took 249.856 s, with 11,679,899,648 bytes peak working set and 7,843,938,304 sampled private bytes. It started with 21,580,980,224 bytes of RAM and 40,502,145,024 bytes of commit available. The one-step, grid-16, seed-42 GLB matched the earlier fixed run byte for byte except for the embedded build identifier. Both binary chunks had SHA-256 `6d8c2b8821bd5c2de20008142d05b9620697e26b48aeae6337b62f6ea13906c5`. The conversion now writes directly to the final projection buffers. The overall process peak did not materially change. This single replay was slower than the earlier run. The machine also ran other work, so the timing does not isolate a loader difference.

With the grid forecast enabled, each of the five shape checkpoints was checked at grid 16 on CPU with three hard limits. Preview and the CLI generation command gave the same reason in all 15 pairs, before loading weights. A 1 MiB cap ruled out the private F32 copies. One byte below the known generation minimum identified mesh decode as the limiting phase. At exactly that minimum the forecast remained unknown and execution could not guarantee the hard limit. There was no output file on these deliberately bounded requests.

The CPU HTTP integration test used the same five local paths at grid 16 and a 1 MiB limit. For each checkpoint, memory preview returned HTTP 200 with an infeasible verdict. Mesh preflight returned 422 with the same reason and byte counts. The generation route returned 400 with that reason. A separate missing-image request with an invalid grid returned a field issue. With simulated free RAM and commit equal to each model's grid minimum, one competing commit byte caused a retryable HTTP 503. Releasing the competing reservation restored the unknown verdict. Run the opt-in tests with `HARTSY_HY3D_SHAPE` set to the model file. For a direct Turbo loader test also set `HARTSY_HY3D_FLASH_VAE` to the external VAE directory.

| Checkpoint | Known decode workspace bytes | Cold private minimum bytes |
|---|---:|---:|
| Mini | 155,385,856 | 7,794,939,140 |
| Base and Multi-View | 177,012,736 | 10,032,878,852 |
| Fast | 177,012,736 | 10,038,129,924 |
| Turbo | 126,615,552 | 9,945,643,268 |

For the Mini replay the minimum is 48,999,164 bytes below the process's sampled private peak. It omits the runtime, allocator overhead, unprofiled stages and data-dependent output. The 3,819,958,234 bytes of file mappings are separate from the private minimum. A warm forecast still includes the weights when checking a cap but asks for only the additional workspace from current free RAM and commit.

### Clef-2 decision retention and Qwen4 gates

On Windows CPU, the local tiny Clef-2 release uses a 32-shard Qwen4 trunk with four layers. Before the ownership change, disposing the pipeline returned the file mappings but left 9,216 native bytes per open until finalization. A tensor lifetime trace found four BF16 router matrices and four BF16 shared expert gates converted to F32 in `MoeFeedForward`. The shared trunk had no references to those converted tensors in its disposal list. After one cached open and three transient opens, the diagnostic run retained 36,864 native bytes.

The trunk now owns the converted matrices and lists the same tensors for dense preload and execution. The revised CPU check retained 1,178,536 mapped bytes and 411,360 native bytes after each request with `keep`, then returned both counters to baseline at disposal. With `unload`, every request returned both counters to baseline. Both modes produced identical responses for two valid requests and refused the control-token case. No collection ran between requests. To repeat, set `HARTSY_CLEF2_TINY_ANSWERS` to `clef2_tiny_answers.json` in the assembled tiny release directory and run `DecisionRetentionIntegrationTests` on its own.

The local 33,014,210,912-byte Clef-2 Q4_K_M GGUF is a separate header check. Its 1,042 descriptors include 40 F32 routers of 256 × 2,048 elements and 40 F32 shared gates of 2,048 elements. Together they account for 84,213,760 bytes on the device and no private F32 widening copies. The engine read all 1,042 descriptors and matched the local release configuration, including PLE layer numbering. No full-size decision ran. Model-free checks also cover non-F32 gate copies in split and host forecasts.

### CSM 1B speech on CPU

The offline seed-42 run started with 21,178,429,440 RAM bytes and 40,247,971,840 commit bytes free. The first completed run took 79.199 s and produced 7,680 mono PCM16 samples at 24 kHz. The waveform ranged from -10,410 to 9,832. Peak working set was 5,874,311,168 bytes and sampled private memory reached 2,870,755,328 bytes. A second fresh CLI using the same offline manifest, two logical CPUs and the same guard on main `431be0949` produced the identical WAV (SHA-256 `268a0e28d5586c827d6215e8740bd09d59eb64eb7e5f8c7c94a06b9149e62817`). Main started with 20,937,162,752 RAM bytes and 40,137,175,040 commit bytes free. It took 59.263 s, peaked at 5,873,217,536 working-set bytes and reached 2,870,222,848 sampled private bytes. The branch ran first. Filesystem cache and competing work were uncontrolled. The branch took 19.936 s longer in this pair and used roughly 1 MiB more peak working set. This checks output integrity against the earlier engine. It has no speech quality reference.

### Hunyuan3D Part on CPU

The full P3-SAM worker loaded the local 450,968,044-byte checkpoint and read the Mini replay GLB. It sampled 100,000 surface points with seed 42. The last completed progress event was 6 of 13, after the first 150 of 400 prompts. The three groups of 50 prompts took 524.682, 496.363 and 519.716 s. At the 1,800.162 s timeout it had reached 3,992,629,248 bytes peak working set and 3,516,755,968 sampled private bytes. Available RAM at the stop was 17,741,647,872 bytes, above the 7 GiB floor. There was no segmented GLB.

A retry with three logical processors and a two-hour timeout completed all 400 prompts in 3,641.164 s. It used the same checkpoint, Mini GLB, point count and seed. At launch it had 21,055,836,160 bytes of free physical RAM and 40,319,131,648 bytes of available commit. Peak working set reached 4,044,324,864 bytes and sampled private memory reached 3,563,278,336 bytes. The resulting GLB was 2,280 bytes. It had a single part, 30 finite vertex positions and 56 triangles with valid distinct indices per face. That checks the CPU path through export. A one-part result on a small fixture does not establish segmentation quality. The measured head workspace excludes encoder, labeling and managed allocations, so it is insufficient as a process cap.

The next change removed duplicate managed first-layer weights and biases from the ten MLPs (9,698,304 bytes by header), writes selected columns directly into the tensors and releases the per-point head buffers before labeling. Those buffers depend on both widths in the file. The three first heads use width 512, and five more use 256. With 100,000 points the eight terms, reused work buffers, ones column and logit weights together account for 2,151,215,360 F32 bytes after the first prompt on CPU. That is a tensor count, excluding the encoder, masks, labeling, other weights and runtime. Full-size peak reduction has not been measured.

The before and after CPU builds each loaded 513 tensors, extracted features on the same 6,000-point ellipsoid, then computed all three masks and IoU scores for one prompt. The raw F32 outputs gave identical SHA-256 `04e08336d59829d3ede53c1e154ff0de626283b192e81e3ae08dcc756ea85450`. This checks a component only. The model-free lane injected an allocation failure at each of the six parameter copies and verified release without collection.

The header-based CPU profile now measures a lower bound on mask prediction. Both checks below used the local 513-tensor F32 checkpoint and two prompts over synthetic features. The loader retained exactly 308,783,140 private bytes (291,714,048 of convolution slices and 17,069,092 of MLP weights) and mapped 450,968,044 bytes. The checkpoint reader itself added no live tensor storage. Both counters returned to their original values after disposal.

| Surface points | Native bytes reused after each prompt | Peak head bytes predicted | Peak head bytes observed |
| ---: | ---: | ---: | ---: |
| 6,000 | 129,087,360 | 129,244,672 | 129,244,672 |
| 100,000 | 2,151,215,360 | 2,153,628,672 | 2,153,628,672 |

The default cold minimum is 2,462,411,812 private bytes. The retained weights count toward a hard cap on a warm request too. A warm request needs only the workspace from current free RAM and commit. The engine retires pending claims as the prepared tensors become live and releases the rest before labeling. The head counters exclude encoder scratch, managed input and mask arrays, labeling and output. They cannot establish a whole-process peak or validate device memory. To repeat, point `HARTSY_P3SAM` and `HARTSY_P3SAM_FULL` at the checkpoint and select `P3SamMemoryTests` in the ThreeD tests.

With the same real P3-SAM checkpoint and Mini GLB, the API tests checked a one-byte cap deficit and a competing commit reservation. Both blocked the plan with HTTP 422. Generation and the streaming endpoint returned HTTP 400 for the cap and 503 for the pending claim. After release, the partial forecast returned to unknown. The five local shape variants also passed the grid and budget comparison again.

### Idol conditioning on CPU

The four Idol and Budget3D variants share the local DINOv3 Huge Plus and FLUX.2 VAE files. These figures are header and allocation estimates for the CPU path. The generic GPU path has no equivalent profile. The first table describes the original single-matrix convolution in the admission replay at `f5b562459`. The bounded implementation below supersedes that estimate.

| Stage | Private minimum in bytes | Mapped file bytes | What survives |
|---|---:|---:|---|
| DINOv3 weight load | 3,362,365,440 | 1,681,247,696 | 20,997,120 bytes of F32 features survive encoder disposal |
| First VAE residual convolution | 6,476,030,976 | 336,211,292 | The minimum includes those features, the RGB tensor, three full-resolution planes of 128 channels and 4,831,838,208 bytes of im2col scratch |

With storage disabled each mapping joins only its own stage. The minimum physical requirement is then 6,812,242,268 bytes. Private commit still peaks at 6,476,030,976 bytes. The engine removes the DINOv3 copies from the pending ledger when they become live. It checks the new VAE claim against fresh RAM and commit readings, excluding features already reflected in the readings. The VAE claim remains until encoding finishes because scratch recurs. Another simultaneous admission can therefore be deferred while scratch is live.

The pre-admission Windows CPU worker for `budget3d-idol` reported build `07586d823`. One denoising step used the prior 256 by 256 BiRefNet cutout, guidance 0, seed 42, token budget 0.0625 and 32,768 splats. At launch RAM had 20,387,614,720 bytes available and commit had 46,016,905,216. The run completed in 1,150.466 s under an 8 GiB sampled process guard. Peak working set was 6,542,307,328 bytes. Sampled private bytes reached 6,515,949,568, exceeding the conditioning floor by 39,918,592 bytes. That floor excludes the process baseline and unpriced stages. Process sampling cannot attribute the gap to individual allocations or establish a whole-run upper bound.

The binary PLY contained 32,768 vertices with 17 finite float properties each. The file SHA-256 was `7a1e9411a3765cecb1cfe4929863123d38e856bc4486c08d6666a850bbbae366`. This checks structure only. The run predates the admission changes. Excluding the build stamp and other header metadata, the vertex data SHA-256 was `197d30f87a4c581a04ce81def1948b603b9858f0a21dcd5dd03d68f2c2d9fcfc`.

The admission replay at `f5b562459` used the same manifest and initial guard. It started with 20,163,432,448 bytes of free RAM and 47,232,593,920 bytes of available commit. The worker completed in 1,329.152 s. Peak working set was 6,548,299,776 bytes, and sampled private memory reached 6,518,837,248 bytes over 6,189 readings, with a longest gap of 362 ms. The observed private peak exceeded the conditioning minimum by 42,806,272 bytes. All 2,228,224 bytes of vertex data matched the earlier run exactly. Elapsed time increased by 178.686 seconds under different concurrent CPU and storage loads. These two runs do not isolate the cost of admission.

The local Budget3D service test checks both preview entry points and generation. One byte below the private minimum fails before image preparation. A generous 12 GiB cap still cannot be guaranteed because the whole pipeline is unpriced. Under Auto a fitting minimum permits execution. Model-free cases exercise unequal physical and commit peaks, both supported VAE layouts, cancellation, competing reservations, pressure after opening the VAE and corrupt sidecars.

#### Bounded CPU convolution

From `06cae461c`, the CPU kernel reuses one F32 im2col window across a batch element's spatial columns. The target is 256 MiB per convolution. The minimum is a single 32-column GEMM tile, or the full matrix if narrower. Windows can cross an output row. Keeping boundaries on whole tiles preserves the scalar tail and the accumulation order. The kernel writes to the destination at the original channel stride. Overlapping input and output require a private copy of the input. The profiled IDOL and DA3 calls use distinct source and destination tensors.

| Current CPU phase | Private minimum in bytes | With mapping charged | Derivation |
|---|---:|---:|---|
| DINOv3 forward | 3,692,004,864 | 5,373,252,560 | The 3,362,365,440 bytes of copies coexist with RGB, two RoPE tensors, three hidden tensors and three SwiGLU intermediates. |
| First VAE residual convolution | 1,912,562,688 | 2,248,773,980 | The same surviving features, pixels and three planes now share 268,369,920 bytes of scratch for 58,240 columns. |

DINOv3 now sets the larger known minimum. The engine retires only the weight copies after loading, keeping 329,639,424 bytes pending for the encoder. It checks again before the forward pass and when opening the VAE. The 18 CPU kernel cases compare windowed and full-matrix results bit for bit, check a separate scalar reference within 1e-5, and cover aliases, batch, stride, padding, tails and overflow. For 504 by 378 DA3 Mono Large the decoder estimate including positions drops to 413,256,448 bytes. The unknown encoder and managed allocations still prevent a complete peak guarantee.

The `8d29fcde8` Budget3D replay used the identical one-step manifest. At launch 18,517,053,440 bytes of physical RAM and 44,579,258,368 bytes of commit were available. In 1,502.433 s it produced the same 32,768 splats. All 2,228,224 binary vertex bytes after the PLY header matched both previous runs, including the same SHA-256. All 557,056 float values were finite.

| Budget3D CPU run | Peak working set (bytes) | Sampled private peak (bytes) | Seconds |
|---|---:|---:|---:|
| Before admission | 6,542,307,328 | 6,515,949,568 | 1,150.466 |
| With admission | 6,548,299,776 | 6,518,837,248 | 1,329.152 |
| With admission and windowed convolutions | 5,441,249,280 | 3,727,515,648 | 1,502.433 |

Compared with the admission replay, the working set peak fell 1,107,050,496 bytes and the sampled private peak fell 2,791,321,600 bytes (42.8%). The new private peak exceeded the DINOv3 minimum by 35,510,784 bytes. It includes the rest of the process. The 6,880 samples had a longest gap of 574 ms, so the private peak could miss brief allocations. Shared CPU load and concurrent builds varied. The longer elapsed time warrants an isolated comparison before drawing speed conclusions.

On the installed DA3 Small checkpoint, a 504 by 490 image forced two convolution windows. The cold decoder prediction was 397,611,584 bytes including weight copies. The cached call predicted 386,204,736 additional bytes. Both matched native tensor bytes plus concurrent scratch exactly. The scratch allocation was 268,406,784 bytes on each call. After the first call the retained native and mapped counts were 11,406,848 and 137,248,940 bytes. Explicit unload returned both counters to baseline. The two depth arrays matched.

A separate CPU CLI replay on `8d29fcde8` used the same 256 by 256 input as the [main comparison](#da3-small-output-comparison). The 65,536 finite floats and both PNGs matched main byte for byte. The run took 7,872 ms, peak working set was 600,100,864 bytes and sampled private memory peaked at 459,726,848 bytes. The 37 process samples had a longest gap of 224 ms. This is a single comparison on a shared machine.

### Fish Realtime1-Mini Thinker and Qwen35 routing weights

The pinned local BF16 Thinker (`ef956067ef3ec89fc59d9391719b5472854d8a59`) uses Qwen35 and borrows expert slices from 15 safetensors shards. A fresh CPU service with a one-row context mapped 72,339,113,016 bytes and allocated 107,684,864 native bytes. Before the fix, the first close left 84,213,760 native bytes pending finalization. That exactly matches 40 layers × (256 routed logits + 1 shared gate) × 2,048 channels × 4 bytes per F32 weight.

After the ownership change, two opens each showed the same mapping and native deltas. Both closes returned both counters to baseline immediately without a collection between calls. Each cycle checked that an overlong prefix failed before the first full projection and that the closed service refused reuse. To repeat, set `HARTSY_FISH_THINKER_DIR` to the existing checkpoint and select `FishThinkerReplyTests.LocalCheckpointOpensAndClosesTwiceWithoutRunningTheFullDecoder` in the Audio tests. The mapped length is virtual address space. This test did not measure resident pages or run a full decoder pass.

A separate two-layer GGUF fixture uses four F16, BF16 and Q8_0 routing matrices. Both the packed and expanded paths predicted and held exactly 768 bytes of F32 routing weights. The routed experts kept their chosen representation. Every widened gate became unreadable on disposal. A SenseNova Loop fixture also checked that temporary casts are gone on return and after a malformed final router.

### CoLa3D on CPU

The three local q20 decomposers loaded 251 tensors for the free variant, 273 for the mask variant and 256 for the point variant. Each ran a forward on six synthetic cells, produced the expected point, query and mask shapes and returned finite mask logits. The geometry decoder also loaded with no skipped tensors and matched every required shape. These checks cover the decomposer forwards and decoder layout only. The complete pipeline and its memory peak still need a run.

### LongCat Avatar video weights on CPU

The Avatar 1.5 and 1.6 INT8 release tests each checked 22 first-block and shared projections against the BF16 release. Neither the released values nor the engine conversion exceeded the half-step bound. Four FP8 feed-forward matrices in blocks 6 and 9 also stayed within their rounding bounds. The Avatar 1.5 Q4_0 GGUF reports `wan` in its metadata. Its loader produced 48 layers and 1,608 tensors, including 528 Q4_0 tensors. The sample covered 57 of 57 names with 49 unquantized matches bit-for-bit and no out-of-bound values across the 14 quantized parts. The worst error reached 0.990 of the bound. These are CPU weight checks. Full video generation, VRAM peaks and end-to-end numerical parity remain unverified by these checks.

## Refreshed inventory on December 27

A new walk at `b16a2da55` found 8,377 supported-extension paths and 7,646 physical files, with no traversal errors. Compared with the first snapshot, 196 identities were new or changed in size and 224 build artifacts were absent. The 13 new JiT-World Ref2VA-r128 shards all passed header inspection. The scanner reused matching successful non-GGUF entries by identity, path, length and modification time. It re-read every GGUF. For each identity below only its last result counts.

| Reader outcome | Files |
|---|---:|
| Accepted headers, including 120 GGUF files | 7,135 |
| Unrecognized layout, 495 binary files and four Python environment files | 499 |
| Safetensors header errors | 12 |

The 12 errors include four empty files, three 3-byte test files, two truncated benchmark files, two files with an invalid header length and one SpectroStream state file with non-object metadata. An accepted header can describe one component, one shard or a test fixture and does not establish that the file holds usable weights.

After the SpectroStream metadata correction, the `f364ee9ec` scan found the same 8,377 paths and 7,646 physical files. It reported **7,136 accepted headers**, including all 120 GGUF files, 499 unrecognized files and the same 11 other safetensors errors. The scanner returned exit code 1 for those errors. The catalog statuses and most recent header record for every file matched the previous corrected scan. The 975 catalog observations across three roots correspond to 324 distinct modality, model and variant combinations.

Across three roots the catalog returned 877 unresolved entries, 8 with incomplete assets, 35 resolved without an estimate, 30 estimates and 25 unavailable estimates. Twenty-three unavailable estimates were for mesh models. Bernini lacked a profile for conditioning and merged adapters. FastFrames-S used an archive that the generic weight estimator could not read. The later host load check below uses its actual generator loader.

The same 136 paths were checked again while P3-SAM and CPU tests were running. The result was 11 resident, 15 infeasible, 101 unknown and 9 resolution-only. Only Llama 3.2 3B Q4_K_M changed verdict. Its separate-projection CPU prefill still needed 17.72 GiB. Available RAM moved from 18.59 to 16.09 GiB, so the later request reported a 1.63 GiB shortfall. This was a live preview only.

### SAM 3 on CPU

The local 3,450,062,241-byte `sam3.pt` matched the catalog SHA-256. Two fresh Windows workers ran `Sam3RealWeightsTests` with `HARTSY_SAM3_CHECKPOINT` pointing to that file. Each loaded the entire model, encoded an 80 × 64 image containing a red 32 × 32 square, segmented it, checked source-size binary masks, finite boxes and ordered scores, then verified that the disposed pipeline refused another call. The top mask was compared with the exact square. Times include test startup and shared host contention.

| Image grid | Mask grid | Results | Top score | Mask intersection over union | Wall time (s) | Peak working set (bytes) | Sampled private (bytes) |
|---|---|---:|---:|---:|---:|---:|---:|
| 336 × 336 | 96 × 96 | 200 | 0.925020 | 0.996094 | 67.422 | 3,943,968,768 | 3,977,465,856 |
| 1008 × 1008 | 288 × 288 | 1 | 0.907166 | 1.000000 | 296.437 | 5,010,964,480 | 5,046,853,632 |

The smaller test retained all 200 queries using a score floor of −1. The default run used the normal threshold of 0.5. Free memory stayed above 15,404,288 KiB of physical RAM and 33,702,148 KiB of commit. These earlier pipeline checks predate the standalone CLI route and stay outside the CLI totals. One synthetic shape does not establish general accuracy or upstream parity.

The standalone CPU CLI at `7521d93b1` then ran the installed checkpoint with the same square, confidence 0.5 and unload retention. It took 279.806 s. Peak working set was 4,258,594,816 bytes and sampled private memory reached 4,222,685,184 bytes. The single RGB mask was binary. Exactly the 1,024 pixels at x = 24–55 and y = 16–47 were white. The intersection over union of 1.0 matched the direct default result. SHA-256 of the decoded RGB bytes was `2a4807ed0cbe82473ec46f8e4362844d6f6cf818e85cec5322684e2c6150fd2a`.

An earlier preprocessing-only preview priced 12,254,208 bytes and omitted the resize buffer. On December 27,
`99249412e` read the same local ZIP tensor table with the .NET 10 CLI in offline mode. For the 80 × 64 input,
`--confidence 0.5 --retention unload` priced 3,449,659,104 bytes of private source tensors, 5,308,416 bytes of RoPE
tables and 24,446,976 bytes of input and preprocessing storage. No backbone widening was necessary. The **3,479,414,496
byte minimum** returned `Unknown` with 15,082,737,664 bytes of available RAM and 34,595,655,680 bytes of commit.
A second preview with `--ram-limit 3GiB` returned `Infeasible` by 246.23 MiB. Neither preview ran a forward pass.

The earlier default-grid test process peaked 1,531,549,984 bytes above this minimum. The comparison includes
test-host overhead, inference workspace and masks. A checkpoint minimum cannot predict that peak. The engine
releases the pending charge for each live input and loaded checkpoint before forwarding, preserving the pending
preprocessing allocation. Mask packing is checked separately when the result count is known.

### Kyutai TTS 1.6B CPU admission on December 27

The offline CLI at `41d2b9160`, `337ef4379` and `be11649eb` inspected the local BF16 DSM backbone, F32 Mimi and default speaker for
`kyutaitts:1.6b-en-fr`. The 4,068,366,276 mapped bytes are separate from 7,416,807,424 private bytes for converted
or copied weights. The transposed speaker adds 256,000 private bytes. These are predictions from the headers.

| Preview input | Scheduled frames | Conditioning and caches (bytes) | Private minimum (bytes) |
| --- | ---: | ---: | ---: |
| No utterance supplied | Unknown | Omitted | 7,417,063,424 |
| One word | 32 | 179,208,192 | 7,596,271,616 |
| Eleven words | 122 | 202,260,480 | 7,619,323,904 |

All three previews returned `Unknown` for the full peak. With a 1 GiB limit, the one-word preview returned
`Infeasible` and the seeded speech command refused the same 7,596,271,616-byte minimum before loading. It exited
with code 1 and wrote no WAV. This check does not measure synthesis or performance. The local GPU and RAID were
occupied by another benchmark. No full speech run is counted here.

An initial mock left the permutation output untouched and reported zero native bytes for cross attention. The corrected
mock writes the output. The CPU self cache also allocates lazily. Its constructor leaves the counter unchanged.
A five-row F32 CPU cache adds 81,920 bytes at each layer’s first append and returns to baseline on disposal.
The engine retires the self-cache claim after the first complete step. A second
claim can use the remaining room during streaming. The codec tail test forces low RAM and commit before a late chunk and
checks that the first chunk is delivered only once. A separate opt-in integration test uses `HARTSY_KYUTAI_TTS_DSM`
pointing to the local DSM file with its matching Mimi and tokenizer alongside it to measure native and mapped
bytes at load and disposal.

Model-free switch tests inject full, partial and zero releases from idle runners. The host window resamples
when another engine retires a reservation during a free-memory probe. The switch and concurrent admission
tests use synthetic readings. They do not establish an OS working-set reduction.

### Local CPU header and refusal checks at d04f51f4f

The offline .NET 10 CLI read the existing checkpoints on Windows with CUDA and Vulkan disabled. These figures are forecasts. The four generation commands below used a 1 GiB RAM limit and all stopped at admission with exit code 1, without creating an output file.

For SenseNova Loop 9B the two text previews used the same 11 prompt tokens, 16 requested tokens and 8,192 cache rows. Both forecast a prefill peak. The local Q4 folder includes a separate F16 vision projector. The Q8 folder has no matching sidecar. These are different file sets, so the two totals cannot isolate the effect of quantization.

| GGUF | Required RAM (bytes) | Available RAM (bytes) | Required commit (bytes) | Available commit (bytes) |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 49,983,849,284 | 16,811,229,184 | 44,176,190,788 | 40,917,004,288 |
| Q8_0 | 52,136,286,084 | 17,084,657,664 | 42,348,609,924 | 41,258,975,232 |

The corresponding text commands reported the same required RAM and commit to two decimals in GiB. Free readings changed between calls. No CPU execution of either full 9B model was attempted.

The four F32 Stable Audio Open Small files contain 2,880,573,576 bytes of tensor data. The one-second preview counted 624,179,328 bytes of retained copies and 805,437,440 bytes of Oobleck workspace. The preview and music command agreed on the 1,429,616,768-byte private minimum. The unrestricted preview returned unknown. Denoising, T5 and the complete forward peak still need measurement.

BiRefNet 512 background removal on an 80 × 64 input required at least 1,387,079,792 bytes in both preview and the vision command. At 8192 × 8192 the matte preview retained that minimum. The composite preview rose to 1,417,488,496 bytes because the output buffers were larger than the decoder join. Both unrestricted forecasts remained unknown.

The same CLI also read four local Qwen3.5 GGUFs with the 11-token prompt and 16 requested tokens. The 0.8B Q4_K_M preview required 4.39 GiB and fit the 16.25 GiB then available. The 4B Q8_0 needed 23.76 GiB. The two 9B Q4_K_M paths needed 44.26 and 45.96 GiB. Those three previews exceeded available RAM. These are Windows CPU projections, separate from the reported 35B MoE incident and from any measured forward.

### BiRefNet CPU admission

At the same revision, the offline matting preview opened all 11 local BiRefNet paths from the inventory with a 640 × 480 source. The two matting paths returned the same minimum. All 11 reported an unknown total peak. No inference is counted from this sweep.

| Catalog model | Processed grid | Known minimum (bytes) |
| --- | --- | ---: |
| birefnet-512 | 512×512 | 1,387,079,792 |
| birefnet-dynamic | 640×480 | 1,474,127,984 |
| birefnet-hr | 2048×2048 | 8,984,012,912 |
| birefnet-lite-2k | 2560×1440 | 3,626,968,736 |
| birefnet-lite | 1024×1024 | 1,063,003,808 |
| birefnet-lucida | 1024×1024 | 2,091,767,072 |
| birefnet-matting | 1024×1024 | 2,091,767,072 |
| birefnet-v2-dis5k | 1024×1024 | 3,476,653,060 |
| birefnet-v2-lite-dis5k | 1024×1024 | 2,368,743,940 |
| birefnet | 1024×1024 | 2,906,466,416 |


Model-free cases exercise F32, F16 and BF16 checkpoint loading, V2 gate dimensions and the different output buffers for matting and compositing. The V2 Lite gate retains 528 channels alongside the normalized RGB. At 1024 × 1024 this phase needs 576 MiB more than the decoder join alone. A byte below a known minimum fails before a forward. A successful minimum check leaves the full estimate unknown.

### BiRefNet HR on CPU

A retry with a longer deadline launched with 21,779,685,376 available physical bytes and 39,936,888,832 available commit bytes. It ran for 361.066 s. The harness stopped only this worker when available RAM dropped to 7,958,278,144 bytes, below its 7.5 GiB floor. Working set reached 14,261,547,008 bytes and sampled private memory reached 16,554,696,704 bytes. This run did not produce a matte or establish the full peak.

### BiRefNet Lite on CPU

A separate attempt to compare all 14 stages of the local Swin Tiny checkpoint to the saved upstream tensors reached the RAM stop at 74.89 seconds. Remaining physical memory sampled at 5,885,928 KiB on the shared host. The harness stopped its worker before a parity result. This is neither a failed numerical comparison nor a measured peak for the model.

On retry the same Lite model matched the local PyTorch reference at all 14 stages. The largest relative RMS error was 3.29e-5. One of 307,200 matte pixels differed by more than one level, with a maximum difference of two. V2 Lite also passed all 18 stages at 1120 × 800 with padded attention windows. Its worst stage relative RMS error was 1.35e-5 and the matte differed by at most one level. The standard V2 Lite reference also passed all 18 stages with a worst relative RMS error of 1.3e-05 and a maximum matte difference of one level. These CPU checks used separate processes and overlapped other host work.

The offline DA3 Metric Large CLI retry at `aa671c6e6` completed in 62,736 ms. The 110-pixel focal length request returned two 101 × 113 PNG files. The worker peaked at 2,606,088,192 working-set bytes and 1,236,504,576 sampled private bytes. This verifies CLI completion separately from the earlier service-level focal length test.

### Refreshed CPU previews for the grouped checkpoints

With the December 27 CPU profiles, the 71 explicit paths produced 67 assessments and four speech resolutions. All 41 images and eight LongCat Avatar video paths reported a load estimate for host-owned bytes. The SDXL load alone required 17,901,883,620 bytes and was declined. The other 48 lacked a full CPU generation peak and remained unknown. These paths can include separate components of one pipeline.

Of the 18 text paths, Granite MoE and Qwen3.5 had resident forecasts and 12 were declined. Clef, Qwen4 and two SenseNova Loop files still lacked a CPU forecast. The load-only figures, rejections and successful previews do not count as executions.

### Explicit GGUF previews

A separate offline CPU sweep of 56 text candidates used the model-only context defaults. It selected each physical file once, used only the first file of a split set, and included text caches and experimental conversions. These are explicit path previews. They do not imply a runnable standalone package.

| CPU verdict | Count | Header architectures |
|---|---:|---|
| Resident | 2 | Granite MoE 1B and Qwen3.5 0.8B |
| Infeasible | 14 | Three Qwen3, three Qwen3.5, two Qwen2, two Llama, two Nanbeige, one MOSS-VL and one Qwen3.5 MoE |
| Unknown | 40 | 20 moss_vl, 13 haru, one nanbeige, two qwen3_5, two sensenova_loop, one clef2 and one qwen4exp |

All 120 distinct GGUF files in the separate header pass parsed. Only 45 contained a tokenizer token table. Of the 40 unknown forecasts, 27 identify a source checkpoint via `hartsy.cache.source` (20 MOSS-VL, five Haru and two Qwen3.5). These are partial weight caches. Two sparse files in the inventory were Haru header fixtures.

Two SenseNova Loop 9B files (Q4_K_M and Q8_0) rendered the embedded Jinja template and produced the same 95 IDs as the saved F32 reference. This verifies tokenization only. The earlier CPU inventory above predates the Loop profile. See the [later CPU admission results](#local-cpu-header-and-refusal-checks-at-d04f51f4f).

The Granite MoE 1B Q4_K_M checkpoint declares 4,096 tokens. After validating intermediate widths against the actual expert stacks, a separate model-only comparison changed the default forecast from 8,472,284,192 bytes at 8,192 rows to 7,683,947,552 bytes at 4,097 rows. The last row is fixed-cache padding. Explicit context, prompt, generation and retention requests keep their own admission checks. This change affects model-only estimates.

The local MOSS-VL-Realtime Q4_K file produces at least 60,142,125,056 bytes of decoder copies on CPU. That covers 42,022,731,776 bytes of F32 conversions and 18,119,393,280 bytes of additional fusions. With 11.73 GiB available, the minimum alone was 44.28 GiB over budget. A separate 1 GiB cap produced the same 56.01 GiB minimum and 55.01 GiB shortfall in the CLI preview and actual admission. The model-free test opens a tiny decoder and compares retained matrix sizes with the projected lower bound. These figures exclude the vision tower, nonquantized weights and runtime buffers.

The Nanbeige 4.3 3B two-visit CPU profile changed two unknown forecasts to infeasible. At default context the Q4_K_M file required 33,372,265,056 bytes and Q8_0 required 35,013,376,608 bytes. With a short prompt, eight requested output tokens and a 1 GiB cap, preview and actual CLI admission stopped at the same prefill requirements of 26.14 GiB and 27.67 GiB. Available physical RAM was around 13 GiB. A third export pads its tensors to rank four and was rejected as unsupported. These attempts produced no tokens.

The 122B Haru preview used a sparse two-shard qwen35moe header fixture with zero-filled payloads. Its two metadata and tokenizer checks passed. It is distinct from the reported 35B model and provides no 122B generation evidence. The Qwen4 preview began at its 10 MiB first shard. The CPU profiler does not use that shard size as a memory requirement.

## Guarded CPU follow-up on December 27

The [case report](FOLLOWUP.csv) covers 218 recorded attempts. Of those, 113 finished with an output, 95 could not start under host pressure, five stopped when available RAM dropped during a run, four timed out and one hit a CPU dtype error. One interrupted DINOv3 directory has no report and is excluded. The completed rows cover 53 distinct catalog keys, including 36 without a completed CLI run in the original snapshot. Combined coverage is 70 of 324. A key can represent several physical checkpoints. A test harness preflight stop does not establish that the model is infeasible in the engine.

The full Cohere Transcribe 2 checkpoint and Nano both ran via the same CLI family. The two [saved rows](FOLLOWUP.csv#L112-L113) show different local selectors, 73,371 and 16,094 ms elapsed, and 5,382,221,824 and 1,224,216,576 bytes of peak working set. A separate count substitutes the Nano catalog entry for the reviewed Nano case using its full fingerprint. That count reaches 71 of 324 checkpoint equivalents. The table retains 70 distinct CLI keys. To inspect a subset without replacing any history, use `python tools/MemoryCampaign/followup.py --dry-run` followed by the batch directories.

Two more physical installations ran with the CPU CLI at `7521d93b1`. The DINOv3 ViT-L/16 copy completed in 17,204 ms with a 1,280,012,288-byte peak working set. Its reported dimension and first eight values rounded to four decimals matched the earlier installation. The CLI prints only that prefix, so this comparison cannot certify the complete vector. The second RMBG installation completed in 24,847 ms with a 1,535,569,920-byte peak working set. The shapes fixture produced the same PNG SHA-256 as the earlier branch run, `a2a88de3853fbadd6d5ecc806ea3dbbf57acfeebdd21910d1b5220c0d7bd1c86`. Neither run adds a new catalog selector.

The combined table counts a key once if any tracked CLI attempt produced an output. Otherwise a failed, interrupted or timed-out worker takes priority over a preflight stop. Of the 239 untried keys, the original scanner found 37 catalog paths, 10 explicit candidates needing identity checks, five incomplete sets and 187 unresolved entries. A catalog path alone does not prove the presence of every input or sidecar. Direct component tests and separate GPU runs are outside this table. Rebuild it with `python tools/MemoryCampaign/followup.py` using the original result directories.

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

Distil-Whisper large-v3 completed a CPU transcription of the neutral speech fixture in 111.640 s with a peak working set of 4,708,134,912 bytes. The transcript contained five words. This run checked completion only. Chatterbox and Kyutai STT 1B initially did not reach their host launch thresholds. After confirming two weight names pointed to one physical file, a Kyutai STT 1B retry used a 14 GiB launch floor and a 6 GiB stop floor. It completed in 165.631 s with peak working set of 4,087,267,328 bytes and sampled peak private memory of 2,085,789,696 bytes. Its output matched the Whisper Small transcript on this clip. Chatterbox later completed in 210.476 s with a peak working set of 4,205,105,152 bytes. Its mono PCM16 WAV contained 15,360 samples at 24 kHz with values from -14,904 to 14,983.

### Repeat of the 136 CPU path checks

At `1cdbb1711`, the original path list produced 11 resident forecasts, 15 refusals, 99 unknowns, nine resolution-only results and two missing paths. Both were tiny Qwen4 test fixtures in an old build directory. The current inventory contained another pair with the same filenames, each byte-identical by SHA-256 to its fixture in the repository. Replacing only those two paths in a fresh copy of the list produced 12 resident, 14 infeasible, 101 unknown, nine resolution-only and no errors. The Qwen4 rows lack a CPU profile. The first pass and second pass used different free-memory readings. Llama 3.2 3B Q4_K_M fit the second time with 17.72 GiB required and 18.59 GiB available for the assumed context. The explicit work below uses fewer KV rows.

### CPU projections under an 18 GiB limit

On Windows, both offline CLI builds used the same local GGUF paths, rendered input, CPU backend, greedy sampling and eight-token budget. The earlier build always created extra projection copies. It refused all three requests at preview. The planner at `8fdb3e2ad` could omit those copies on all three. These figures include the checkpoint mappings and 512 MiB of headroom. The runs shared the machine with other work. Free memory varied between readings.

| Checkpoint | Prompt / KV rows | Earlier forecast (bytes) | Separate projections (bytes) | Copies avoided (bytes) | Peak phase |
|---|---:|---:|---:|---:|---|
| Llama 3.2 3B Instruct Q4_K_M | 41 / 50 | 22,825,501,504 | 15,426,749,248 | 7,398,752,256 | Prefill |
| Llama 3.2 3B Instruct Q8_0 | 41 / 50 | 24,228,023,104 | 16,829,270,848 | 7,398,752,256 | Prefill |
| Qwen3 4B Q4_K_M | 14 / 23 | 28,572,078,368 | 19,134,894,368 | 9,437,184,000 | Logits and sampling |

The Q4 Llama request launched with 22,491,488,256 bytes of RAM and 40,740,294,656 bytes of commit available. Execution reported the same 14.37 GiB peak and 6.89 GiB savings as preview. It returned seven tokens before a stop in 30.642 s. The CLI reported 6,204 ms to the first token and 1.3 decode tokens/s. Working set reached 14,990,008,320 bytes and sampled private memory reached 12,957,048,832 bytes against a 13,407,371,552-byte commit forecast. The working set exceeded the estimate before headroom by 100,129,984 bytes. Process measurements include runtime overhead and can miss transient peaks. This verifies completion and a nonempty text file. There was no full-size fused reference. The other two rows are forecasts only.

The separate `warm-stream` check repeated the same 40-token prompt twice per load with greedy decoding, a 12-token output budget and `--ram-limit 18GiB`. The model returned two tokens with no cached prompt tokens on each pass. All four output digests matched. Preview and execution agreed on CPU and 7,398,752,256 bytes of omitted copies. Cold means the engine slot was empty. The OS page cache was left alone.

| Cycle | Slot | Forecast incremental RAM (bytes) | Forecast commit (bytes) | First visible text (ms) | Total (ms) | Decode tokens/s |
|---|---|---:|---:|---:|---:|---:|
| 1 | Cold | 15,427,224,400 | 13,407,846,704 | 23,823 | 25,132 | 0.77 |
| 1 | Warm | 557,547,568 | 20,676,656 | 5,604 | 6,877 | 0.79 |
| 2 | Cold | 15,427,224,400 | 13,407,846,704 | 12,807 | 14,547 | 0.58 |
| 2 | Warm | 557,547,568 | 20,676,656 | 5,489 | 6,733 | 0.81 |

Working set peaked at 15,012,220,928 bytes and sampled private memory at 12,977,053,696 bytes. Available RAM stayed above 7,283,348 KiB and available commit above 27,522,432 KiB. The slot disappeared after both explicit unloads. Private memory fell to 44,744,704 and 74,539,008 bytes respectively in separate process samples. The first-visible-text measurement includes loading and differs from model-only time to first token. Two tokens per reply give little evidence about sustained throughput.

For a negative control the CLI preview and text command both refused a 1 MiB limit on all three checkpoints above and on Qwen2.5 Coder 7B Instruct Q4_K_M and Q6_K. The two Coder forecasts required 35,699,886,112 and 37,271,011,360 bytes after excluding 17,058,750,464 bytes of projection copies each. All five matched on phase, required amount, cap and saved copies. The two Coder diagnostics also included fresh readings for free RAM and its deficit, which changed between processes. No generation file was produced. These negative controls and the warm tests are outside the CLI completion counts.

### Kim Vocal 2 on December 27

The CPU separator matched the saved ONNX Runtime 1.32.0 reference for the local checkpoint. The 44.1 kHz normalized stereo stem had relative RMS errors of 8.064 × 10⁻⁷ on the left and 8.010 × 10⁻⁷ on the right. The guarded test took 258.2 seconds and available RAM stayed above 7,618,200 KiB. This stand-in reference covers the network and stem. The official audio-separator wrapper and soxr high-quality resampling remain unverified.

### Cohere Transcribe on December 27

The full Cohere Transcribe 2 checkpoint completed an offline English CLI request in 73,371 ms, with 12,542,918,656 bytes of RAM and 30,649,806,848 bytes of commit available at launch. Peak working set was 5,382,221,824 bytes and sampled private bytes reached 1,098,727,424. The original 21 GiB campaign launch threshold had prevented this run. The retry used an 11,900 MiB start threshold and stopped the worker if free physical RAM went below 6 GiB. The output was checked for presence. There was no reference transcript for this input.

The same batch started Bark with 13,103,706,112 available bytes. After 59,097 ms the harness stopped the process as free RAM dropped below the 6 GiB safety threshold. Peak working set was 6,165,184,512 bytes and sampled private bytes reached 3,095,724,032. This attempt did not establish whether Bark can finish.

The converted Bark package stores a 4,516,754,656-byte safetensors file under the PyTorch filename. In a separate test the actual three-stage GPT and EnCodec runner loaded twice, using the local file and BERT vocabulary explicitly. Each time the live mapping counter rose by exactly the file length and returned to baseline on disposal. The checkpoint reader now borrows the mapped tensors for the runner lifetime, avoiding a private copy of 4,516,658,184 payload bytes. This does not establish a peak for synthesis.

Separately, the Nano checkpoint matched the CPU reference at every compared decoding position. Arabic, English and Japanese had zero argmax differences over 58, 36 and 31 positions. The worst relative encoder output difference was 6.282 × 10⁻⁶. Four alignment tokenizer tests passed, including all 56 transcript word lists (1,883 words). This comparison used saved reference dumps with local weights.

On the later full Bark retry at `aa671c6e6`, the same offline model and seed ran to completion in 405,250 ms. The guard observed 22,900,314,112 bytes available physical RAM and 41,107,329,024 bytes available commit at launch. The process peaked at 3,946,893,312 working-set bytes and 298,393,600 sampled private bytes. The WAV contained 48,000 mono PCM16 samples at 24 kHz and was non-silent. No waveform reference was available. The earlier run stopped under pressure, so these are not matched performance measurements.

The CosyVoice 2 0.5B retry used the installed package and a local 2.175-second reference. It completed in 76,042 ms with 21,789,810,688 physical bytes and 39,649,431,552 bytes of commit available at launch. The process reached a 5,193,629,696-byte working set and 4,274,380,800 sampled private bytes. The non-silent mono PCM16 WAV contained 18,240 samples at 24 kHz. This checks execution and output format only.

### Batch transcription replay

The local CPU CLI used the same speech fixture with the new Whisper profile. All byte counts below are bytes. Private memory was sampled during the run. The three completed transcripts were byte-identical to their earlier CPU campaign outputs for the same selector.

| Selector | Mapped weights | Required conversions and decode cache | Peak working set | Sampled peak private | Wall seconds |
|---|---:|---:|---:|---:|---:|
| whisper:tiny | 151,062,464 | 23,937,024 | 279,982,080 | 89,477,120 | 5.982 |
| whisper:tiny.en | 151,060,980 | 23,937,024 | 281,468,928 | 89,800,704 | 5.632 |
| whisper:small | 966,995,880 | 143,622,144 | 1,210,101,760 | 201,924,608 | 31.902 |
| distilwhisper:large-v3 | 1,512,875,328 | 3,065,518,080 | — | — | guard skipped |

The mandatory allocation is a lower bound. Private peaks exceeded it by 58–66 million bytes on the completed runs. Process overhead, input and feature buffers and forward workspaces are outside this estimate. Mapped pages can also contribute to the working set. The forecast stays unknown when these are the only measurements. DistilWhisper needed 3,025,623,040 bytes for conversions plus a 39,895,040-byte decode cache, and the replay never reached its 17 GiB launch threshold. Its earlier completion predates the profile.

The new `warm-asr` check on the CPU repeated this fixture twice in one process per selector. Each of the eight cycles observed a cold runner, a cached runner and then a cold preview after explicit unload. All sixteen calls produced a nonempty transcript identical across the four calls for their selector. Times include decoding the waveform. Other work was active, so elapsed time alone cannot identify a speedup.

| Selector | Cycle 1 cold / warm ms | Cycle 2 cold / warm ms | Process peak working set in bytes | Final working set after unload in bytes |
|---|---:|---:|---:|---:|
| whisper:tiny | 3,996 / 1,707 | 1,994 / 1,951 | 280,485,888 | 99,287,040 |
| whisper:tiny.en | 3,497 / 2,138 | 2,203 / 1,661 | 280,756,224 | 98,533,376 |
| whisper:small | 28,162 / 21,989 | 15,743 / 15,068 | 1,204,674,560 | 90,292,224 |
| distilwhisper:large-v3 | 124,427 / 80,646 | 92,877 / 79,266 | 4,703,825,920 | 3,110,445,056 |

DistilWhisper ran with 14 GiB free at launch as the minimum for this separate check. The warm forecast fell from 3,065,518,080 bytes to 39,895,040 because conversions were already resident. After the final unload the next preview reported a cold runner, yet private memory was still 3,074,895,872 bytes. Dropping a model reference does not immediately return the managed heap to Windows. The table uses process-reported working set peaks. The external sampler overflowed a 32-bit counter on this run, so no sampled private peak is reported for it.

For Whisper Small the second cold run retained 1,055,670,272 working-set bytes at return. The following warm run unloaded its runner and left 90,292,224 bytes. The observed decrease of 965,378,048 bytes is close to the 966,995,880-byte mapping. Process readings include runtime activity and cannot establish that every page belonged to the mapping.

### MusicGen and Stable Audio Open Small

Both unversioned catalog keys were unresolved in the frozen snapshot. The Windows worker used existing local files, disabled downloads and requested one second of a nonmusical click with seed 42. It ran on CPU at `8d29fcde8`. The MusicGen small alias points to the combined 2,364,428,104-byte F32 checkpoint. Stable Audio Open Small used the local transformer, conditioner, VAE and T5-base files with one denoising step. These were fresh processes. PCM was nonconstant. There is no independent reference for audio quality or cold versus warm reuse.

| Model | Seconds | Peak working set (bytes) | Sampled private (bytes) | Samples | Longest gap (ms) | PCM16 frames |
|---|---:|---:|---:|---:|---:|---|
| MusicGen small | 38.806 | 2,350,657,536 | 164,823,040 | 182 | 241 | 32,000 mono at 32 kHz |
| Stable Audio Open Small | 208.505 | 3,834,503,168 | 1,469,788,160 | 961 | 298 | 44,100 stereo at 44.1 kHz |

The PCM payload hashes were `38331dd38135a94224751c094b84a70f854713b1e0abdde441d283fe2a9ac3c8` and `00d31b0e3be77d340c04daad6841c0729155135b16387184131dea8a9df03de5` respectively. The separate launch readings are in [FOLLOWUP.csv](FOLLOWUP.csv). The large difference between working set and private memory shows why mapped checkpoint size alone cannot predict commit.

A later MusicGen small replay at `988eaa1d6` added `--retention unload --multi-gpu off`. It timed out during loading after 300.157 s, with no waveform. The worker peaked at 607,727,616 bytes of working set and 132,808,704 sampled private bytes. At the stop 17,792,454,656 bytes of RAM and 37,026,185,216 bytes of commit remained available. The deadline fired before the host guard. This attempt establishes neither an allocation failure nor output parity with the earlier successful Auto call. Compare both policies under the same storage load before attributing the timeout.

Two fresh CPU processes at `7521d93b1` repeated the same MusicGen request on a quieter host. Auto completed in 38.690 s and the unload configuration in 8.702 s. Peak working sets were 2,353,168,384 and 2,351,513,600 bytes. Sampled private peaks were 165,629,952 and 170,631,168 bytes. Both produced the original 32,000 mono PCM16 samples byte for byte. The second worker could reuse the OS page cache, so the timings cannot establish a policy speedup. These runs predate the cancellation changes.

#### AudioGen Medium CPU minimum on December 27

Three existing AudioLab files named `state_dict.bin`, `compression_state_dict.bin` and `pytorch_model.bin` contained safetensors. The CPU CLI read their headers offline. The decoder, EnCodec and T5 require at least 8,368,601,368 private bytes including conversions and fusions. The eager reader has no block streaming for this checkpoint.

| Seconds | Guidance | Rows | Workspace bytes | Minimum private bytes | Verdict |
|---:|---:|---:|---:|---:|---|
| 1 | 1 | 1 | 69,009,408 | 8,437,610,776 | Unknown |
| 1 | 3 | 2 | 100,270,080 | 8,468,871,448 | Unknown |
| 1 | 1 | 1 | 69,009,408 | 8,437,610,776 | Infeasible with a 1 GiB limit |

At `376ec714f` the generation command with the same 1 GiB limit returned the preview's refusal, exited with code 1 and produced no WAV. The first two rows are previews only. A second guidance row adds 31,260,672 bytes of decoder KV. Text, cross-attention, audio decoding and temporary load buffers remain unmeasured. The configured limit is 6.86 GiB below the minimum in the third case.

#### MusicGen Small CPU minimum

The local combined safetensors file has 612 F32 tensors. The CPU preview separates 2,364,348,696 bytes of mapped tensor data from 93,130,240 bytes of private EnCodec weight-normalization output. Decoder self-attention allocates both keys and values in each of 24 layers for every simultaneous guidance row, including the delayed codebook positions.

| Seconds | Guidance | Rows | Positions | KV bytes | Minimum new private bytes on cold load |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 53 | 10,420,224 | 103,550,464 |
| 1 | 3 | 2 | 53 | 20,840,448 | 113,970,688 |
| 10 (default) | 3 (default) | 2 | 503 | 197,787,648 | 290,917,888 |

The first two rows used explicit CLI arguments. The third used the recipe defaults and reported `assumedDefaults`. A 1 KiB RAM limit on the second request failed during the preview. With no limit all three returned `Unknown`. These are forecasts. The middle row is 50,852,352 bytes below the earlier sampled private peak. That comparison includes process overhead and unprofiled workloads in a different build. It cannot establish how much of the gap was text encoding, cross-attention or final audio decode. Warm admission charges the KV workspace again while leaving the existing copies in the live reading. Rollback tests simulate new pressure and cancellation before cache publication.

### Additional speech checkpoints

The CPU run of Whisper Medium took 194.118 s and peaked at 3,535,663,104 bytes. Medium.en took 159.606 s and peaked at 3,534,036,992 bytes. Both matched the earlier Whisper Small transcript byte for byte. The two variants used their own local release directories.

A subsequent batch run of DistilWhisper Large v3.5 took 191.370 s with 3,160,424,448 bytes peak working set and 135,630,848 bytes sampled private peak. Whisper Large v3 Turbo took 123.498 s with 5,029,896,192 and 3,379,875,840 bytes respectively. Both transcripts matched Whisper Small on this clip. The guard skipped Large v2 and Large v3 in that batch. A first attempt to retry Large v2 failed to start the runtime because the test build directory was missing the CLI runtime configuration. It is excluded from the model results. Running the intact build with 14,179,184,640 bytes free physical RAM and 31,891,709,952 bytes available commit completed Large v2 in 444.708 s. Its peak working set reached 6,912,356,352 bytes and sampled private memory reached 711,299,072 bytes. The transcript matched Whisper Small. Large v3 still did not reach its launch floor.

The streaming transcription service completed all seven additional selectors below on the same short speech clip. Six transcripts matched Whisper Small. Distil Large v3 matched Whisper Tiny instead. This comparison checks output stability on one clip. It does not establish recognition quality, the maximum duration of a stream or an incremental latency bound.

| Streaming variant | Wall seconds | Peak working set in bytes |
|---|---:|---:|
| small | 25.315 | 1,207,824,384 |
| small.en | 56.293 | 1,211,502,592 |
| medium | 225.173 | 3,541,098,496 |
| medium.en | 117.230 | 3,541,880,832 |
| distil-large-v3.5 | 199.693 | 3,161,305,088 |
| distil-large-v3 | 108.622 | 4,709,117,952 |
| large-v3-turbo | 100.123 | 5,030,387,712 |

### Additional component checks

These offline CPU tests used existing local weights with two logical processors. Peak working set is for the test process. These results are separate from CLI completion and GPU verification.

| Component | Check | Wall seconds | Peak working set in bytes |
|---|---|---:|---:|
| Ming-Image BF16 VAE | Tiled and whole RGBA at 32 × 32 and finite output at 48 × 48 | 10.125 | 538,185,728 |
| Wan 2.1 VAE | Nine frames, streaming encode and decode matched whole clip within 10⁻⁵ | 23.516 | 1,813,458,944 |
| Wan 2.1 BF16 VAE | Latent and decoded pixels matched F32 copies exactly | 27.485 | 2,182,770,688 |
| Hunyuan3D-Omni control encoder | Four branches matched a local PyTorch calculation, maximum relative RMS 2.35 × 10⁻⁷ | 3.641 | 134,983,680 |
| Universal Brain Base | Eight EEG windows, maximum token error 6.10 × 10⁻⁵ | 150.234 | 922,214,400 |
| FLUX.2 BF16 VAE | Two decodes matched a local Diffusers 0.35.1 F32 reference, relative RMS 1.71 × 10⁻⁶ | 12.234 | 616,976,384 |
| FLUX.2 F32 VAE | Two decodes matched the corresponding reference, relative RMS 1.72 × 10⁻⁶ | 8.047 | 521,302,016 |
| SilentCipher | Recovered an embedded payload from 2 s of speech at 44.1 kHz | 30.062 | 594,714,624 |

The five-second SilentCipher run reached the 135 s timeout with 822,353,920 bytes of peak working set. The 48 kHz check remains open. The Omni comparison checks the encoder formula with the same staged weights and omits full mesh generation.

### PixVid text encoder and AuraFlow lifetime

The local 1.3B 480p PixVid checkpoint and scaled FP8 umT5-XXL sidecar were read offline. The earlier 512 by 512, 21-frame header estimate was 4,388,514,594 bytes. Including the encoder preload of 8,832,106,496 bytes and the existing 1 GiB activation allowance raises the estimated resident device peak to 9,905,848,320 bytes. The text phase follows the selected encoder device. Its activation allowance remains heuristic. This preview did not run the transformer.

A separate Windows CPU component run used the local 1.3B transformer and convolutional pixel head with zero text features, seed 42, one step and CFG 1. At `063bb0e69` the sampler decoded two distinct, nonuniform 128 by 96 RGB frames. All 73,728 OKLab values were finite. The first step finished in 54,208 ms. Peak working set was 3,668,303,872 bytes with 17,649,172,480 bytes of RAM and 36,655,165,440 bytes of commit available at launch. The native buffer counter rose from zero to 191,961,124 bytes at the step and read 3,428,352 bytes immediately after disposal. This test excludes umT5 and does not certify the complete CLI request or a GPU fit.

The residual matched three owned Wan caches exactly. The 512 by 1,536 F32 text projection held 3,145,728 bytes, the two 96 by 128 RoPE tables held 98,304 bytes, and 30 broadcast rows held 184,320 bytes. The CPU test now hashes each RGB frame and checks the native byte counter directly after disposal. Using the same test logic with the older Diffusion assembly reproduced the 3,428,352-byte failure. At `d94d48d0d` teardown releases these tensors and leaves borrowed inputs intact. All 76 focused offline tests passed.

| Diffusion build | Available RAM / commit (bytes) | Step 1 (ms) | Peak working set (bytes) | Native bytes at step / after disposal |
|---|---:|---:|---:|---:|
| `2f3c7d649` | 19,303,677,952 / 41,465,266,176 | 19,117 | 3,670,982,656 | 191,961,124 / 3,428,352 |
| `d94d48d0d` | 19,527,622,656 / 41,627,398,144 | 22,135 | 3,667,791,872 | 191,961,124 / 0 |

Both runs produced the same raw RGB frame hashes in order. These are lifecycle checks on the fixed input. They do not measure throughput.

1. `8961946319b7497d627fff5aa37269d184d1c99646672fde4ca96dda351c09f4`
2. `f1c7186e44135bf8e564a343bd25a9496e4ca9fa7d8e9a65e96057c33a93cf60`

Code review found that cold Auto could skip the GPU claim when the denoiser projection came from headers alone. At `e4d92b519` the loader also checks the encoder phase on its assigned GPU. Every prompt checks current room before preloading and reserves the missing weights plus any activation allowance not already held. A missing free reading yields an unverified warning on Auto and prevents verification of a forced budget. The 20 focused checks passed, including the installed 1.3B header, simulated primary and secondary devices at exact fit and one byte short, unknown telemetry, warm reuse and reservation release.

A subsequent review found two warm-run gaps. At `ef6629929` a refused reservation on one card preserves other caches. A concurrent driver failure still triggers cleanup. At `988eaa1d6` a capped PixVid request includes already-resident encoder weights when checking the cap and charges only missing uploads against physical free memory. A retained denoiser must fit beside the encoder when explicitly kept. Automatic retention can release that pipeline's denoiser before preload. The expanded 71-case check passed with the same local header and simulated GPU budgets. Hard per-device limits on a multi-device recipe remain unsupported.

Through the first prompt, the CPU path charges 5,979,979,776 bytes of private memory including a 160 MiB projection cast. A GPU text encoder removes that host cast. Both prompts share a 1,610,612,736-byte position bias cache. The encoder file contributes a separate 6,735,906,897 bytes of mapped backing. The installed-header test rejected a CPU commit reading one byte below the minimum. Missing or unrecognized sidecars cannot give a confident fit. CPU generation remains unpriced.

Two model-free AuraFlow tests exercised release after success and a missing layer after T5 conversion. The recipe frees owned casts, including widened embeddings, while borrowed originals stay readable. Neither test ran a real denoiser or measured a GPU cache.

### FastFrames safetensors on CPU

In the mixed F16, BF16 and F32 fixture, both the conventional filename and a renamed container produced the same CPU plan. The real generator loader owned one F32 copy of each half tensor, borrowed F32 inputs and created a separate F32 patch matrix. The owned tensor totals matched the projection. The generator mapping was counted separately. A synthetic L header with 40 blocks, width 5,120 and one full-sized attention matrix per block projected 5,111,808,000 bytes for frame K/V at five frames and 53,673,984,000 bytes at 81. The preview and admission checks both rejected a one-byte commit deficit. With sufficient room the full peak stayed unknown. These fixtures do not establish a GPU estimate or a completed L clip.

Before decoder history accounting, the December 27 CPU CLI read the local FastFrames-L `dit.safetensors` and companion headers at 832 × 480. The 1,095 generator tensors required 57,153,966,336 bytes of F32 copies. The forecast tracked 37,380,299,049 mapped bytes across the files separately.

| Frames | Known host allocations through rollout | Free at preview | Shortfall |
|---:|---:|---:|---:|
| 5 | 71,975,239,424 bytes | 19.67 GiB | 47.36 GiB |
| 81 | 120,628,469,504 bytes | 19.59 GiB | 92.76 GiB |

With a 1 GiB RAM limit, both preview and a five-frame generation request reported the same 66.03 GiB deficit. The command stopped at admission with no output frames. The full peak and output parity remain unverified.

#### CPU decoder history

At `fb08f572f`, both formats also reserve the F32 inputs retained by the causal depthwise blocks. One latent uses one input per block. Subsequent latents retain two. For a 1,536-wide decoder with three blocks on a 30 × 52 grid, this adds 28,753,920 bytes on the first step and 57,507,840 bytes from the second step. The forecast uses the decoder header, including on L where the generator is wider.

In the checked-in CPU rollout, a refusal before frame-cache allocation left no decoder claims materialized. A refusal before the second latent retired one input per block. The successful three-latent retry retired the second input on the next step and stopped increasing the charge there. Both resident and staged K/V routes produced the same nine frames as their controls. Host and commit reservations fell by the same amount after each allocation. Synthetic one-byte-short checks include the new history in the CPU minimum.

### FastFrames-S training archive

Before clip accounting, with the existing `framewise-2step.pt`, local sidecars and scaled FP8 umT5, the CPU preview for 832 × 480 and five frames reported at least 13,296,676,608 bytes through the first prompt plus 7,683,820,289 bytes of mapped files. Preview and a real generation request with a 1 GiB RAM limit both reported an 11.38 GiB shortfall. The worker exited in 566 ms. With no cap and 12.07 GiB of RAM available, the same forecast was short by 321.87 MiB. That measurement stopped at the prompt. The clip estimate below supersedes it for generation.

| Allocation | Predicted retained bytes | Predicted load peak in isolation | Actual tensor bytes |
|---|---:|---:|---:|
| Generator, F16 host staging for GPU | 2,837,993,600 | 2,892,837,888 | 2,837,993,600 |
| Generator, F32 for CPU | 5,675,987,200 | 5,675,987,200 | 5,675,987,200 |
| KV refiner | 1,384,824,320 | 1,389,530,624 | 1,384,824,320 |
| Pixel decoder | 255,492,096 | 255,657,984 | 255,492,096 |
| CPU Wan patch copy | 393,216 | 393,216 | Tiny fixture only |
| Scaled FP8 umT5 F32 copies | 4,201,594,880 | 4,201,594,880 | 4,201,594,880 |
| umT5 first prompt bias | 1,610,612,736 | — | Tiny fixture only |

#### Installed FastFrames headers after decoder history accounting

With `82bdbc925` both installed CPU variants included 57,507,840 bytes of decoder history at 832 × 480. The L estimate increased by precisely that amount at both lengths and its mapped bytes stayed unchanged.

| Checkpoint | Mapped bytes | Minimum owned bytes at 5 frames | Minimum owned bytes at 81 frames |
|---|---:|---:|---:|
| L | 37,380,299,049 | 72,032,747,264 | 120,685,977,344 |
| S | 7,683,820,289 | 14,384,893,696 | 25,402,437,376 |

On this host both L cases and the longer S case exceeded available RAM. The five-frame S forecast returned Unknown because the full peak is unmeasured. Under a 1 GiB host limit both five-frame commands refused before generation with the same text as their respective previews. Neither produced frames.

#### FastFrames clip accounting on December 27

The engine uses the same 4n+1 pixel frame grid as generation. For S, the transformer has 30 layers of width 1,536 with 1,560 tokens per latent. On CPU each layer writes F32 keys and values for the full clip. Forced offload on CPU also allocates two staging pairs. On a GPU the placement selects resident or offloaded rows after checking the available VRAM, so the header forecast leaves host cache bytes unset. The runtime uses the actual storage precision, including wider last pairs. A warm run needs new frame rows even when the pipeline and all position biases are already cached.

The following are CPU projections from the component inventory above. The last group of four F32 pixel frames coexists with its copy, the clean latent and all previous RGB frames. The F32 prompt embedding adds 8,388,608 bytes. The 167,772,160-byte CPU projection cast ends before rollout. The minima exclude optional text K/V, other workspaces, mapping residency and allocator overhead.

Wan's text projection flattens all leading dimensions. A sliced prompt shaped `[1, 512, 4096]` has 512 rows, just like `[512, 4096]`. For FastFrames-S, storing those keys and values in F32 across 30 blocks costs 188,743,680 bytes. Reading the batch dimension alone formerly counted 368,640 bytes. When RAM or commit cannot accommodate the optional CPU cache alongside the mandatory rows, FastFrames can recompute the projections each pass. PixVid also uses the actual row count and needs one context without classifier-free guidance, two with guidance.

| Pixel frames | Latents | CPU frame K/V bytes | Output and latent bytes | Cold minimum before history | With decoder history |
|---:|---:|---:|---:|---:|---:|
| 5 | 2 | 1,150,156,800 | 39,936,000 | 14,327,385,856 | 14,384,893,696 |
| 81 | 21 | 12,076,646,400 | 130,990,080 | 25,344,929,536 | 25,402,437,376 |

CLI previews at `33721e0a2` matched the cold minima before decoder history. The final column adds the new history calculation and awaits a fresh S preview. Five frames returned an unknown full peak. For 81 frames, 19.06 GiB of host room was 4.54 GiB short of the known minimum. At a 1 GiB RAM limit the five-frame preview and generation request both reported a 12.34 GiB deficit before any output. These are header and refusal checks.

The checked-in two-layer fixture ran on CPU with three latents. A sliced eight-token prompt and a flat prompt produced the same nine RGB frames, both with text K/V retained and when the optional reservation was denied. The first write accounted for two 36,864-byte pairs, or four pairs with forced staging. Injected refusals before allocation and before the second latent allowed a clean retry. The completed retry returned identical RGB bytes to the original pipeline in both modes. Separate fake-transfer tests injected partial pin allocation, upload, wait, fence and free failures. Unconfirmed transfers keep both buffers and pin charges until the same backend drains them. These checks did not exercise a CUDA driver failure or run a full S or L clip.

#### Component load measurements

Each CPU prompt also needs 167,772,160 bytes of temporary storage to widen the largest packed projection for a linear operation. Cached biases remove the first-prompt charge on later calls but leave this CPU scratch requirement unchanged. This extra charge follows the text encoder device, even when the generator uses a different device.

The generator test loaded the 825 selected tensors twice in one process. Peak working sets were 3,223,154,688 and 6,008,954,880 bytes for F16 and F32. After the two disposals the working set fell to 330,571,776 and 331,694,080 bytes. F16 loading checks staging only. The two companion loaders ran together in a separate process with 2,940,133,376 bytes peak working set and 2,021,232,640 private bytes after loading. Loading the local scaled FP8 umT5 through the shared video loader produced a 6,729,461,760-byte peak working set and 4,671,414,272 private bytes after loading. Disposing the registered owners left 427,814,912 bytes of working set and 449,036,288 private bytes. The encoder reported 1,610,612,736 bytes still needed for the first 512-token position biases. The real encoder did not run a forward pass. The table compares the sum of owned tensors against the plan. Process memory also includes checkpoint pages, temporary conversions, the runtime and the test framework. These tests do not measure an end-to-end GPU rollout.

### Additional loader and graph checks

Nine offline checks used the local music and live music assets without generating audio. Five Magenta RealTime 3 TFLite graphs matched the recorded graph structure and its state header matched the decoder fixture. The YuE2 legacy decoder matched the names and shapes of 435 VAE tensors in the full checkpoint. The Ace Flash conditioning tokenizer matched the reference IDs. A separate check loaded the release language model, verified its tokenizer and disposed the loader. That test took 5.744 s including discovery. The latter check used the CPU loader with no model forward pass.

### Haru speech assets

Eight Haru-4B GGUF files use the separate speech.cpp model layout. Five other GGUF files are generated projection caches. Neither group is a standalone Hartsy text model. For the native Haru-4B BF16 release, the CPU diagnostic converted 45 real projections across seven layers to Q8_0, Q6_K and Q4_K in memory. All 45 diagnostic rows were present. The run took 43.563 seconds. This is a conversion check without a numerical acceptance threshold or speech generation.

### Restore coverage

The local scan found SeedVR2 operator fixtures but no complete SeedVR2 restore checkpoint. A second search found no matching signature in 486 large safetensors headers. The ZIP tests use synthetic views of shared storage, dropped buffers and transposed matrices. They check that the loader reads only retained tensors. Device refusal, automatic sizing, phase rollback and retries use model-free tests. These results provide no full-size restore peak or output comparison.

### RVC v2 pitch alignment and format replay

The local Nova HD conversion used a 16,384-sample mono input at 22,050 Hz, the local ContentVec and RMVPE companions and the same CPU command for the native PyTorch and converted safetensors files. It produced 75 mel frames. Five pool and upsample stages used to yield only 64 rows. Decoding 75 rows read beyond the posterior. The first two runs of each format produced different PCM even within the same format (cosine 0.99340 and 0.99419).

Following [RMVPE mel2hidden](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/81eed5e8f68b6bed1789f682fe78cdd324495afc/infer/rmvpe.py), the audio library now pads the time axis to 96, runs both GRU directions on the padded timeline and projects the original 75 rows. With only the audio assembly changed, four fresh CLI processes wrote identical mono PCM16 WAV files (34,560 samples at 48 kHz, SHA-256 `f84ec6f33ff4ff07cca047ee9d8efefdf800ddf9471a786d1c38677001a2ef67`). This establishes replay and format agreement on this clip. There was no independent reference waveform.

| Checkpoint | Elapsed ms | Largest working set in bytes | Largest sampled private bytes |
|---|---:|---:|---:|
| Converted safetensors | 18,163 and 12,116 | 1,205,374,976 | 551,178,240 |
| Native PyTorch | 11,109 and 13,853 | 1,211,473,920 | 614,379,520 |

The full release-mode CLI rebuilt at `21686053a` emitted the same hash for both files. The converted checkpoint took 15,762 ms with a 1,205,313,536-byte peak working set and 550,154,240 sampled private bytes. Native PyTorch took 8,216 ms with 1,208,524,800 and 610,476,032 bytes respectively. These timings include startup and competing host work.

### Other audio

NeuTTS Air ran on CPU without a reference in 142.664 s. The worker peaked at 3,358,408,704 bytes of working set and 2,212,687,872 sampled private bytes. Its mono PCM16 WAV had 34,080 samples at 24 kHz, with values ranging from -19,059 to 25,339. This verifies a non-silent output. Voice quality and the spoken content remain unchecked.

After a competing video job finished, Kim Vocal 2 completed in 137.949 s, Resemble Enhance in 97.882 s, F5 v1-base in 166.327 s and Fish Speech 1.4 in 25.647 s. SparkTTS 0.5B took 518.951 s. Fish Speech 1.5 took 262.101 s and IndexTTS 1.5 took 319.531 s. Both Qwen3TTS 0.6B variants produced audio, with CustomVoice at 96.029 s and Base at 497.225 s. StyleTTS2 LibriTTS completed in 17.726 s and Demucs HTDemucs in 57.597 s. The Deformer small run stopped at its 720 s timeout with a sampled peak working set of 1.51 GiB. A retry of the same DeFormer model also timed out after 1,800 s at 1,620,197,376 bytes peak working set. It still had 10.60 GiB of physical headroom when stopped. The low-memory retries completed both the native ONNX and safetensors variants of Piper, multiple Whisper checkpoints, DA3 Small, PocketTTS and two Kokoro copies.

BiRefNet general finished the 101 by 113 abstract portrait fixture on CPU in 127.757 s. Its working set peaked at 4.92 GiB. The matte and cutout PNGs decoded, but the mask was uniformly zero. A separate shapes control with a circle and square on white completed in 189.551 s. Both shapes had sampled alpha 254 and the background sample was zero. BiRefNet Matting completed in 583.201 s on the shapes fixture. Both runs produced nonconstant masks and the standalone matte equaled the cutout alpha. This is a structural check. Matting did not select the square at the sampled point.

The same shapes test completed on BiRefNet V2 DIS5K (373.554 s), Lucida (181.165 s) and Lite 2K (206.876 s). Their peak working sets were 5.15, 4.57 and 11.09 GiB respectively. All three produced varying alpha values with 15,185, 15,373 and 15,309 nonzero pixels. The output RGB values matched the input, and each matte channel matched the cutout alpha byte for byte.

DA3 Mono Large and Metric Large passed their direct CPU service tests on a synthetic 100 by 70 scene using the local weights. Mono checked depth and the sky mask. Metric checked the depth change when the focal length doubles. Their respective wall times were 92.406 s and 123.422 s, with test-host working sets peaking at 2.451 GiB and 2.444 GiB. These service checks are excluded from the CLI totals.

The DINOv3 image route at `71a514169` reran the earlier failing CLI case with the existing ViT-L/16 weights and portrait. The CLI reported a 1,024-dimensional embedding. The worker ran for 21.010 s with 6.38 GiB free physical RAM and 16.31 GiB of available commit at launch. Its sampled peak working set was 1.19 GiB. This checks the dispatch, load and forward pass. Comparison to a reference vector remains open.

A separate path audit found 32 primary GGUF checkpoint sets and 41 primary image sets after grouping shards. Five GGUF sets and one image set had local execution evidence. Two image GGUFs appear in both lists. These counts cover the scanned roots and available local run logs. They omit sidecars, fixtures, vocabularies and separate GPU-agent runs. Installation completeness and distinct product counts cannot be inferred from filenames.

At `5e619d27d` the CPU preview also checked all 71 paths in the grouped primary sets. The 41 images returned one infeasible and 40 unknown results. Of 18 text checkpoints two returned resident, nine infeasible and seven unknown. All eight videos returned unknown. Four speech models resolved without a forecast. In this build 48 image and video requests had no device-memory reading or CPU-specific projection. The seven text layouts without CPU profiles were Clef2, Moss-VL, two Nanbeige files, Qwen4 and two SenseNova Loop files. These checks did not generate outputs.

The subsequent CPU-only replay returned host byte estimates for all 41 images and eight videos. A partial load estimate does not certify generation. SDXL needed 16.67 GiB and had 14.62 GiB available when measured. The other 48 image and video forecasts remained unknown. The seven text layouts above remained unprofiled.

### SD 1.5 CPU load

For the local `v1-5-pruned-emaonly-fp16.safetensors`, the engine forecast 492,241,920 bytes for the 196 CLIP-L conversions and a retained 2,132,696,762-byte mapping. The default forecast distinguishes anonymous copies from mapped pages. With a 1 MiB RAM cap both the 512 by 512 preview and the one-step generation request refused the 469.44 MiB of copies before construction. The CPU convolution cache and generation peak remain unverified. The model-free test checks mandatory storage against the encoder's actual tensor ownership. The [earlier CUDA run](CUDA.md) used a separate workload.

A separate uncapped CPU run generated a 128 by 128 PNG in 68.143 s using one step, CFG 1 and seed 42. The worker peaked at 5,294,374,912 bytes of working set and 3,196,813,312 sampled private bytes. The one-step image was noisy. This run checks construction and execution only. The working set exceeded the CLIP copies plus file mapping by 2,669,436,230 bytes. That difference includes the process, kernel copies and workspace. It does not isolate activation memory.

## DINOv2 standalone CPU admission

The December 27 inventory contained three local F32 encoders. The CPU CLI at `062e988dd` used their raw paths and a 64 MiB RAM reserve. Each uncapped preview returned a resident forecast. With a 1 GiB limit the preview and vision request reported the same deficit for each checkpoint and wrote no embedding. These are real header checks and intentional refusals. The estimates cover a single embedding, excluding the caller's input image, process startup and driver memory.

| Local checkpoint | Header tensors | Tokens | Borrowed weights, bytes | Additional commit, bytes | Physical peak, bytes | Deficit at 1 GiB |
|---|---:|---:|---:|---:|---:|---:|
| Omni Large | 439 | 1,370 | 1,217,470,464 | 69,140,912 | 1,286,611,376 | 203.01 MiB |
| Paint 2.1 Giant | 727 | 1,370 | 4,545,916,928 | 122,450,352 | 4,668,367,280 | 3,428.10 MiB |
| SAM 3D Large with registers | 344 | 1,374 | 1,217,486,848 | 69,321,136 | 1,286,807,984 | 203.20 MiB |

The pretraining mask is unused. The hub file has four registers and 24 fused QKV weights of shape `[3072, 1024]`. Three row views borrow each source. The Giant file has 40 SwiGLU input weights of shape `[8192, 1536]`. During splitting, the projection and both halves coexist with the residuals and normalization output. Each workspace includes a 4 MiB allowance. The Small, Base and mixed-precision cases use synthetic headers. None of these CPU estimates verifies a GPU budget.

The CPU service fixture at `9c27a40bc` sampled mapped and native bytes before conversion and again at the forward check. For entirely converted encoders the second reading had zero new mapped bytes and exactly the forecast owned copies. A mixed fixture retained the full mapping alongside the copies. Cancelling at that check returned both counters to their original values with no cache entry. These are loader observations on small fixtures, separate from the local F32 header checks.

The automated service tests check failure before conversion, cancellation after conversion and cancellation while queued for a GPU. They reopen failed mappings exclusively on Windows. The allocation tests inject failures during projection, attention, output, activation and intermediate feature collection. Run `Dinov2MemoryIntegrationTests` with `HARTSY_DINOV2_EMBED` pointing to an installed file for an independent cold and warm CPU comparison.

At `c644df548` the offline vision and reservation filters passed 172 cases. Six skipped, including the real symbolic-link change on this Windows host. The injected link resolver detected a target switch with identical size and write time, then a size change behind an unchanged link. The SAM 3 loader released its runner without forwarding when the file changed during construction. The stamp uses resolved path, size and last write time. It cannot detect an edit preserving all three. A separate test retired RAM or commit claims during a DINO probe. After one retry a one-byte shortfall was still detected. Repeated overlap was deducted before judging outstanding reservations.

## DINOv2 CUDA output comparison

A standalone embedding probe used Omni Large F32 on an RTX 3060 (12 GiB, driver 610.88, cuDNN 9.21). We alternated the pinned main build `6af4ecc2d` and branch build `8f3b9cb8d` twice. Each process made a cold and a warm call and released its backend. Cold means the first call in that process. We did not flush the OS cache. The four processes used the same checkpoint and probe, with matching hashes for all 257 PTX files.

| Build and round | Available RAM / commit (MiB) | Available GPU (MiB) | Peak working set (MiB) | Private after warm (MiB) | Sampled GPU free drop (MiB) | Cold / warm (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Main 1 | 19,469.5 / 37,179.2 | 10,304 | 648.7 | 2,198.1 | 1,208 | 11,507 / 1,108 |
| Branch 1 | 16,915.6 / 35,410.0 | 10,399 | 649.4 | 2,198.8 | 1,117 | 2,423 / 1,301 |
| Main 2 | 16,789.0 / 35,223.2 | 10,390 | 648.8 | 2,199.8 | 1,345 | 1,996 / 798 |
| Branch 2 | 17,311.4 / 35,625.9 | 10,302 | 651.8 | 2,200.2 | 1,364 | 2,091 / 942 |

All eight vectors had 1,024 finite F32 values and squared norm within 0.0001 of one. Each had SHA-256 `e0757e07598c47f96b0ff4d1f49cec10e59f8117ca9e89acb255a23ecaff14c3`. Process reads were 2,365.4 to 2,365.5 MiB per pair. They include cached reads. No call retried. Both branch warm calls were slower than their paired baseline. The first cold call varied by several seconds and two rounds cannot establish a throughput trend. Device-wide free memory sampled with nvidia-smi includes other allocations and can miss short peaks. These observations establish output parity for this probe only. The GPU admission forecast remains unverified.

## DINOv3 CPU admission

At `cbee04d46` the F32 ViT-L/16 profile forecast 1,169.65 MiB, including 1,212,514,304 bytes of borrowed tensor data and 13,955,584 bytes for forward execution and allocation overhead. The two-call test used a 2 GiB server limit. A 1 MiB request failed both before loading and after a successful call with the preview's diagnostic. Warm refusal preserved the cached encoder. The next call produced exactly the same 1,024 floats and unloaded it. The process working set went from 393,166,848 bytes before the first forward to a cold high-water mark of 1,580,347,392 bytes, a 1,132.18 MiB increase. The process peaked at 1,588,232,192 bytes overall and ended the unload at 366,399,488 bytes. This includes runtime allocations and page reclamation. Warm admission allows for every borrowed page to fault back in because the mapping alone does not prove residency.

The standalone CLI with the same model and the original portrait used `--ram-limit 2GiB --ram-reserve 256MiB`. It finished in 5.203 s with 12.81 GiB physical and 31.13 GiB commit headroom at launch. The sampled whole-process peak of 1,219.70 MiB includes startup. Its embedding file matched `71a514169` byte for byte (SHA-256 prefix `784d50d469da3eb7`). The component estimate covers only the model and its forward pass.

## Individual speaker packs

The [speaker sweep](SPEAKERS.csv) at `1032b151e` used the existing installed English PocketTTS and Kokoro voices, CPU, a fixed input and seed 42, with a new process for each case. All 55 outputs decoded as nonconstant mono 24 kHz PCM16 and had distinct PCM hashes. This checks that the voice options changed the output. It does not measure speaker similarity, naturalness or transcript accuracy. Both catalog IDs already had execution evidence, so these runs add variants without increasing the catalog completion count.

| Model | Voices | Median process time | Range | Largest sampled working set |
|---|---:|---:|---:|---:|
| PocketTTS | 27 | 3.667 s | 2.100–9.845 s | 678.2 MiB |
| Kokoro | 28 | 4.850 s | 3.362–10.273 s | 805.8 MiB |

## DA3 decoder and retention on CPU

The six local F32 checkpoints ran through the engine with a synthetic 504 × 14 RGB input. Single-image cases ran cold, warm and after unload. Small, Comfy Small and Base also processed a second distinct image jointly. Every layout returned identical depth arrays across the repeated equivalent calls. Unload returned live native and mapped bytes to their starting values without a collection between calls.

The first measurement showed a cold-only difference of 56,832 bytes on Small, 113,664 on Base and 151,552 on the large models. The interpolated grid has 36 patch positions and a class token. Multiplying those 37 positions by each encoder width and four bytes accounts for the difference. The revised check reads the actual cached grid and counts new positions once across the views. A change of orientation invalidates reuse even at the same area.

After the correction, the incremental prediction equaled the observed maximum of owned tensor bytes plus simultaneous CPU im2col scratch on all 21 calls. File extents are separate. Each entry below gives bytes for one call.

| F32 checkpoint | File mapping | Private weights | Cold one | Warm one | Cold pair | Warm pair |
|---|---:|---:|---:|---:|---:|---:|
| Small | 137,248,940 | 9,469,952 | 21,023,936 | 11,497,152 | 24,392,576 | 14,865,792 |
| Comfy Small | 137,254,980 | 9,469,952 | 21,023,936 | 11,497,152 | 24,392,576 | 14,865,792 |
| Base | 541,518,028 | 37,806,080 | 59,926,208 | 22,006,464 | 65,675,648 | 27,755,904 |
| Mono Large | 1,336,734,448 | 0 | 37,884,160 | 37,732,608 | — | — |
| Metric Large | 1,336,734,448 | 0 | 37,884,160 | 37,732,608 | — | — |
| Comfy Mono Large | 1,336,748,056 | 0 | 37,884,160 | 37,732,608 | — | — |

These counters exclude managed caches, input decoding, other native scratch, driver memory and allocator overhead. Larger grids, other shapes and GPU execution can peak elsewhere. The overall forecast stays unknown unless the known minimum already exceeds the available budget. This is a service measurement, separate from CLI completion counts.

All 17 targeted HTTP checks passed with the three official Small, Mono and Metric paths set. They covered source-sized depth and camera or mask responses, equal refusal messages for one-byte deficits, unsupported hard caps, server limits, shape-only input rejection, warm previews and explicit unload.

### DA3 Small output comparison

For the F32 Small checkpoint and the local 256 × 256 shapes PNG, the expected result was exact equality. The CPU CLI ran with two logical processors and downloads disabled. Each process used a fresh output directory. The main build used `431be0949`. The branch build contained the changes through `9cb92a126`. Each build included 257 PTX files. The CPU runs did not use them.

| Run | Elapsed ms | Peak working set bytes | Sampled private bytes | Free RAM at start | Commit room at start |
|---|---:|---:|---:|---:|---:|
| Main 1 | 11,263 | 624,402,432 | 484,794,368 | 18,015,375,360 | 42,126,458,880 |
| PR 1 | 10,633 | 624,459,776 | 484,491,264 | 17,787,547,648 | 39,862,018,048 |
| Main 2 | 7,990 | 623,460,352 | 484,474,880 | 17,641,046,016 | 39,887,822,848 |
| PR 2 | 10,375 | 624,664,576 | 484,769,792 | 19,509,473,280 | 44,764,516,352 |

All four runs had identical SHA-256 prefixes for `depth.npy` (`15f8dfe28024`), `depth.png` (`2608084b03f4`) and `image.png` (`143cf98e278c`). The second main call finished 2.385 s earlier than the following PR call. Other jobs ran on the host and filesystem cache state varied. This verifies the output, with insufficient evidence for a performance conclusion. Only the two branch calls count toward the follow-up CLI table.
