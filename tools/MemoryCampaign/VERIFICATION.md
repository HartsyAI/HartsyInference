# Local memory verification, 2026-12-26

On Windows, the [offline campaign](README.md) used .NET 10, an i7-9700K and existing weights on E:. The comparison
used CLI builds from `639a1ceb6` and the Auto memory worktree. Other jobs were active. Only the CPU lane is covered
here.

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

A later Hunyuan3D Mini CPU case used the 256 by 256 shapes fixture with one flow step, grid 16 and seed 42. The worker timed out after 360 seconds without producing a GLB. Its sampled peak working set was 10,197 MiB with 6,811 MiB private. The model still has no dedicated memory estimate.

The Grog3D CPU shape encoder consumed 1,900,498 cells from the saved real input and produced 4,436 latent cells, matching the upstream count. The maximum absolute difference was 1.34 × 10⁻⁵ and relative RMS was 3.34 × 10⁻⁷. Encoding took 342.6 s. The testhost peaked at 5.43 GiB working set. This is encoder parity only. The separate Paint 2.0 worker never started because available physical memory remained below the 16 GiB campaign threshold during the 180 s admission window.

## Guarded CPU follow-up on December 27

The [case report](FOLLOWUP.csv) is a snapshot taken during the next replay. Of 121 results, 44 finished with an output, 73 could not start under current host pressure, three stopped when available RAM dropped during a run, and one timed out. The completed rows cover 28 catalog keys. Nineteen had no completed CLI run in the original snapshot, bringing combined coverage to 53 of 324. The same key can represent several physical checkpoints. None of the host preflight stops establishes that the model is infeasible in the engine.

After a competing video job finished, Kim Vocal 2 completed in 137.949 s, Resemble Enhance in 97.882 s, F5 v1-base in 166.327 s and Fish Speech 1.4 in 25.647 s. SparkTTS 0.5B took 518.951 s. Fish Speech 1.5 took 262.101 s and IndexTTS 1.5 took 319.531 s. Both Qwen3TTS 0.6B variants produced audio, with CustomVoice at 96.029 s and Base at 497.225 s. StyleTTS2 LibriTTS completed in 17.726 s and Demucs HTDemucs in 57.597 s. The Deformer small run stopped at its 720 s timeout with a sampled peak working set of 1.51 GiB. The low-memory retries completed both the native ONNX and safetensors variants of Piper, multiple Whisper checkpoints, DA3 Small, PocketTTS and two Kokoro copies.

BiRefNet general finished the 101 by 113 abstract portrait fixture on CPU in 127.757 s. Its working set peaked at 4.92 GiB. The matte and cutout PNGs decoded, but the mask was uniformly zero. A separate shapes control with a circle and square on white completed in 189.551 s. Both shapes had sampled alpha 254 and the background sample was zero. BiRefNet Matting completed in 583.201 s on the shapes fixture. Both runs produced nonconstant masks and the standalone matte equaled the cutout alpha. This is a structural check. Matting did not select the square at the sampled point.

The same shapes test completed on BiRefNet V2 DIS5K (373.554 s), Lucida (181.165 s) and Lite 2K (206.876 s). Their peak working sets were 5.15, 4.57 and 11.09 GiB respectively. All three produced varying alpha values with 15,185, 15,373 and 15,309 nonzero pixels. The output RGB values matched the input, and each matte channel matched the cutout alpha byte for byte.

DA3 Mono Large and Metric Large passed their direct CPU service tests on a synthetic 100 by 70 scene using the local weights. Mono checked depth and the sky mask. Metric checked the depth change when the focal length doubles. Their respective wall times were 92.406 s and 123.422 s, with test-host working sets peaking at 2.451 GiB and 2.444 GiB. These service checks are excluded from the CLI totals.

The DINOv3 image route at `71a514169` reran the earlier failing CLI case with the existing ViT-L/16 weights and portrait. The CLI reported a 1,024-dimensional embedding. The worker ran for 21.010 s with 6.38 GiB free physical RAM and 16.31 GiB of available commit at launch. Its sampled peak working set was 1.19 GiB. This checks the dispatch, load and forward pass. Comparison to a reference vector remains open.

A separate path audit found 32 primary GGUF checkpoint sets and 41 primary image sets after grouping shards. Five GGUF sets and one image set had local execution evidence. Two image GGUFs appear in both lists. These counts cover the scanned roots and available local run logs. They omit sidecars, fixtures, vocabularies and separate GPU-agent runs. Installation completeness and distinct product counts cannot be inferred from filenames.

At `5e619d27d` the CPU preview also checked all 71 paths in the grouped primary sets. The 41 images returned one infeasible and 40 unknown results. Of 18 text checkpoints two returned resident, nine infeasible and seven unknown. All eight videos returned unknown. Four speech models resolved without a forecast. In this build 48 image and video requests had no device-memory reading or CPU-specific projection. The seven text layouts without CPU profiles were Clef2, Moss-VL, two Nanbeige files, Qwen4 and two SenseNova Loop files. These checks did not generate outputs.

## DINOv3 CPU admission

At `cbee04d46` the F32 ViT-L/16 profile forecast 1,169.65 MiB, including 1,212,514,304 bytes of borrowed tensor data and 13,955,584 bytes for forward execution and allocation overhead. The two-call test used a 2 GiB server limit. A 1 MiB request failed both before loading and after a successful call with the preview's diagnostic. Warm refusal preserved the cached encoder. The next call produced exactly the same 1,024 floats and unloaded it. The process working set went from 393,166,848 bytes before the first forward to a cold high-water mark of 1,580,347,392 bytes, a 1,132.18 MiB increase. The process peaked at 1,588,232,192 bytes overall and ended the unload at 366,399,488 bytes. This includes runtime allocations and page reclamation. Warm admission allows for every borrowed page to fault back in because the mapping alone does not prove residency.

The standalone CLI with the same model and the original portrait used `--ram-limit 2GiB --ram-reserve 256MiB`. It finished in 5.203 s with 12.81 GiB physical and 31.13 GiB commit headroom at launch. The sampled whole-process peak of 1,219.70 MiB includes startup. Its embedding file matched `71a514169` byte for byte (SHA-256 prefix `784d50d469da3eb7`). The component estimate covers only the model and its forward pass.

## Individual speaker packs

The [speaker sweep](SPEAKERS.csv) at `1032b151e` used the existing installed English PocketTTS and Kokoro voices, CPU, a fixed input and seed 42, with a new process for each case. All 55 outputs decoded as nonconstant mono 24 kHz PCM16 and had distinct PCM hashes. This checks that the voice options changed the output. It does not measure speaker similarity, naturalness or transcript accuracy. Both catalog IDs already had execution evidence, so these runs add variants without increasing the catalog completion count.

| Model | Voices | Median process time | Range | Largest sampled working set |
|---|---:|---:|---:|---:|
| PocketTTS | 27 | 3.667 s | 2.100–9.845 s | 678.2 MiB |
| Kokoro | 28 | 4.850 s | 3.362–10.273 s | 805.8 MiB |
