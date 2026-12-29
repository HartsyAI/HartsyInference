# Kim_Vocal_2 vocal separator (UVR MDX-Net)

The C# port of the vocal separator that LongCat-Video-Avatar runs before its audio encoder. Code: `src/HartsyInference.Audio/Models/Separation/` (network, STFT loop),
`src/HartsyInference.ModelAssets/CheckpointConverters/KimVocal2OnnxConverter.cs` (graph binder), `src/HartsyInference.Engine/Audio/Fx/` (runner, catalog).
Status and evidence: [MODEL_STATUS_AUDIO.md](../Checklists/MODEL_STATUS_AUDIO.md).

## Pins

| Item | Value |
|---|---|
| File | `vocal_separator/Kim_Vocal_2.onnx` in `meituan-longcat/LongCat-Video-Avatar-1.6` (Avatar 1.5 ships the same file), 66,759,214 bytes |
| sha256 | `ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b` (the LFS oid) |
| MDX row | md5 of the last 10,240,000 bytes `970b3f9492014d18fefeedfe4773cb42` (checked) gives n_fft 7680, dim_f 3072, dim_t 2^8, compensate 1.009 in audio-separator's `mdx_model_data.json` |
| Reference | LongCat-Video `longcat_video/audio_process/vocal_separator.py` @ `58eb336edc5c8c63389838727e40b8c18434e54e` over `audio-separator==0.30.2` (`mdx_separator.py`, `uvr_lib_v5/stft.py`, `spec_utils.normalize`) |
| Licence | Not stated by the file, by the LongCat repo (its MIT covers the Avatar weights), or by the UVR repositories read for this record (the UVR GUI code is MIT; nothing says the weights are; `TRvlvr/model_repo` has no LICENSE). Recorded as unknown; the identity row says `other`. |

## Graph in the released file

178 nodes, 220 initializers, input `input` and output `output` both `[B, 4, 3072, 256]` (channels: left real, left imaginary, right real, right imaginary; then frequency, then time).
Ops: Conv 40, Relu 66, MatMul 22, BatchNormalization 27, Add 11, Mul 5, ConvTranspose 5, Transpose 2. Conv, MatMul and ConvTranspose weights have anonymous numeric names;
only BatchNorm parameters keep their module names. Binding is by walking the node order (`KimVocal2OnnxConverter`), checking every op, attribute and data-flow edge.

```
first:      Conv 1x1 (4 → 48) → Relu → Transpose [0,1,3,2]            # layout becomes [C, T, F]
encoder i:  3 × (Conv 3x3 pad 1 → Relu) → TDF → Add(residual)         # i = 0..4, widths 48 96 144 192 240
            Conv 2x2 stride 2 → Relu                                   # halves T and F
bottleneck: 3 × (Conv 3x3 → Relu) → TDF → Add                          # width 288, F 96, T 8
decoder i:  ConvTranspose 2x2 stride 2 → BatchNorm → Relu → Mul(skip)  # skip = encoder (4 − i) block output; multiplicative, not additive
            3 × (Conv 3x3 → Relu) → TDF → Add
last:       Transpose [0,1,3,2] → Conv 1x1 (48 → 4)                    # no activation
TDF:        MatMul over F (F → F/8) → BatchNorm → Relu → MatMul (F/8 → F) → BatchNorm → Relu
```

F per level 3072, 1536, 768, 384, 192, 96 (the MatMul weights are `[in, out]`, no bias). 16,667,524 conv and linear parameters plus BatchNorm vectors.
Findings that differ from the earlier plan: the decoder skips are `Mul`; the exporter already folded the BatchNorms that follow convs (the conv weights are
anonymous and carry biases), so what remains is the 22 TDF BatchNorms (per-channel affine after a MatMul shared across channels, which cannot fold into it) and the
5 ConvTranspose BatchNorms (folded here along weight axis 1, `[Cin, Cout, kh, kw]`). Epsilon is read from each node (`epsilon`, default 1e-5).

Ops the engine did not have: none. `IBackend.Stft` is radix-2 only (n_fft 7680 = 2⁹·3·5 is not a power of two) and the CPU `ConvTranspose2d` is the scalar default, so the STFT uses `FftPlan`
(mixed radix 2/3/5, the same plan Rnnoise uses) and `IStft.Apply` (Bluestein for 7680); the per-channel affine runs as a 1x1 depthwise conv and `Linear` takes the MatMul.

## Pipeline (matches LongCat's `separate_vocals`)

1. Mix: 44.1 kHz stereo (a mono source duplicated), peak-normalized to 0.9 across both channels when it exceeds 0.9 (`spec_utils.normalize`; the `min_peak` branch never fires).
2. Optional crop to `min(ceil(duration · 44100) + chunk, N)` samples. LongCat passes `generate_duration + 1 s`.
3. chunk = 1024 · 255 = 261,120; trim = 3840; gen = chunk − 2 · trim = 253,440; pad = gen + trim − N mod gen; mixture = zeros(trim) ‖ mix ‖ zeros(pad); step = ⌊0.75 · chunk⌋ = 195,840.
4. Per chunk (zero-padded to chunk): `torch.stft(n_fft 7680, hop 1024, periodic Hann, center, reflect)`, first 3072 bins, bins 0–2 zeroed, network, zero-pad bins to 3841, `torch.istft`.
5. Blend with `numpy.hanning(actual)` (symmetric), divide by the window sum, trim, × compensate 1.009, normalize to 0.9 again, mean of the two channels, resample 44.1 → 16 kHz, crop to `ceil(target · 16000 / 44100)`.

`audio-separator`'s own `demix` and LongCat's `_demix_batched` do the same arithmetic; LongCat batches two chunks per model call, which changes nothing numerically. This port follows LongCat's function.
The port runs one chunk per call.

Not reproduced bit for bit: librosa's default `soxr_hq` resampler. The port uses the engine's `SincResampler.ResampleSoxrHqStandIn`, a Kaiser-windowed sinc fitted on 2026-11-26 to the response measured from python-soxr 1.1.0 (-6 dB at 0.956872 of the lower rate's Nyquist, beta 13.04, 97 samples of the lower rate on each side). Fitted per ratio, this form matches soxr's response to under 1e-6 for 24 kHz to 16 kHz and 44.1 kHz to 22.05 kHz, with half-widths of 96.8 and 97.3; the one set shipped uses 97, which leaves 7.2e-5 on white noise at 24 to 16 kHz. For ratios with many phases (44.1 kHz to 16 kHz, 24 kHz to 44.1 kHz) soxr's measured response droops by about 1e-3 below the cut-off, and at 44.1 to 16 kHz its sine gain in the transition band differs from the shipped filter by up to 6e-3 (the first stand-in: 6e-2); neither is reproduced. C# against `soxr_hq`, relRMS, with the first stand-in (64-crossing squared-cosine sinc, roll-off 0.955) and the current one:

| Signal, rates | First | Current |
|---|---|---|
| Separated vocals, second clip, 44.1 to 16 kHz | 2.5e-3 | 2.3e-4 |
| Separated vocals, 8 s test mix (stand-in reference stem), 44.1 to 16 kHz | 2.7e-4 | 2.5e-5 |
| LongCat `man.mp3` (82 s), 44.1 to 16 / 22.05 kHz | 1.8e-3 / 1.4e-3 | 1.7e-4 / 1.6e-5 |
| The same speech at 24 kHz to 16 / 22.05 / 44.1 kHz | 1.8e-3 / 1.4e-3 / 8.1e-4 | 1.4e-5 / 1.6e-4 / 8.6e-5 |
| The same speech at 48 kHz to 16 / 44.1 kHz | 1.8e-3 / 3.5e-6 | 1.4e-5 / 3.3e-6 |
| White noise, four rate pairs | 9.5e-3 to 9.9e-3 | 7.2e-5 to 1.1e-3 |

The 24 and 48 kHz inputs were made from `man.mp3` with `soxr_vhq`. `KimVocal2ParityTests.SixteenKilohertzVocalsMatchSoxrHq` holds the first two rows below 1e-3 on the reference's own stem; `SoxrHqStandInTests` pins the 24 to 16 kHz and 44.1 to 16 kHz transition bands without Python. Kernel rows are about 20% longer than before at 44.1 to 16 kHz.
Loudness normalization is not part of the separator: LongCat applies it downstream (`-23 LUFS`, off for Avatar 1.6, on for 1.5 and 1.0).

## Engine

`hartsy fx separate <wav> -m kim-vocal-2` extracts vocals. The LongCat-Video-Avatar
`--separate-vocals` route runs separation ahead of generation. See [audio status](../Checklists/MODEL_STATUS_AUDIO.md) for measured coverage.

## Known limits

- Precision and adapters: the network runs in F32 only. The released weights are one 32-bit float ONNX file, so there is no quantized release to compare against, and the model takes no LoRA adapter.
- `ExactGemmScope` turns on one backend-wide `HighPrecisionGemm` property, and `fx separate` uses it on the engine's own backend. Audio, image and video generations on one device are serialised by the audio lock and `DeviceGate`, so nothing else runs during a `Forward`. With `vram.sameGpuConcurrent` on, or for host work that uses `ComputeBackend` without the gate, concurrent work also gets exact GEMMs while a scope is open (BF16 weights are then upcast on every call). Overlapping scopes are counted per backend since 2026-12-04, so the last one to close restores the original setting.

## Reference checks

`KimVocal2ParityTests` compared F32 output with `dump_kim_vocal2_reference.py`
(`audio-separator` 0.30.2, onnxruntime 1.32.0, librosa 0.11.0, 2026-11-26).
On the CPU mix fixture, STFT relRMS was 1.8e-7, the worst block 1.2e-6 and normalized
stems 8.1e-7 / 8.0e-7. Check resampling separately.

| Check | Result |
|---|---|
| Second clip, CPU F32 (2026-11-26) | First 7.44 s of LongCat-Video `assets/avatar/single/man.mp3` (at `58eb336e`, sha256 `6ddd02fda20d883d602fd59bcaf75ad1e17c6f6c5b8fb35e382a8bc792b03f18`), cut to 16-bit WAV with soundfile 0.14.0 (sha256 `0c04ffada9f6a71c667fba53f1cf9fe9206e4782d2348994bd4a645758a38767`), stand-in reference with python-soxr 1.1.0: STFT 1.8e-7, block outputs at most 1.0e-6, network 5.4e-6, normalized stem 6.2e-7; 16 kHz vocals 2.5e-3 with the first stand-in, over the limit, and 2.3e-4 with the current one. Chunks finished at 65.5 / 126.7 / 171.5 s (Release, 8 logical cores) |
| `--separate-vocals` through a video recipe (2026-11-26) | Server RTX 4090, Release CLI at `1ce13303a`: LongCat-Video-Avatar 1.6, 640x368, 93 frames at 25 fps, seed 1234, prompt "a person speaking". Driving audio: an 8 s mix of a synthetic Dia speech clip (sha256 `645ee208…`) and a script-synthesized backing. SI-SDR against the clean speech: the mix -6.48 dB, a standalone `fx separate` stem of it 22.78 dB, the video's audio track (AAC, 44.1 kHz stereo) 20.06 dB; the limits set before the run were at most 3, at least 13 and at least 10 dB. Exit 0, 533 s wall, GPU-wide peak 20,296 MiB from an 800 MiB baseline, no out-of-memory or NaN lines. The log has `Separating the driving audio's vocals on the CPU before generation (4.7s of audio)` and the separator's load line. Output sha256 `674d7a1637c4d13535062ca851e37a09b6f3498b61fef95bc5ecac67cb5e7564`. Lip sync and frame quality are not claimed. As reported by the GPU test session; files on that host (`/home/hartsy/evidence/peer-job-as-2026-11-26`) |

## GPU runs with the real weights

2026-11-26, RTX 4090 (driver 595.99.02), commit `dfb769638`, `KimVocal2ParityTests.SeparatorMatchesOnnxRuntime` (since renamed `SeparatorMatchesTheReference`). Reference: the stand-in script of that commit (torch 2.15.0 CPU, onnxruntime 1.32.0,
scipy `resample_poly`; no audio-separator, librosa or soxr) on a 7.44 s clip from a LongCat speech file; weight sha256 verified. Reported by the GPU test session; its logs are on that host, not in the repository.

| relRMS | CUDA, TF32 GEMM | CUDA, exact GEMM | Vulkan |
|---|---|---|---|
| STFT, chunk 0 | 1.79e-7 | 1.79e-7 | 1.79e-7 |
| Worst block (limit 1e-4) | **1.70e-3** | ~1.55e-6 | ~1.66e-6 |
| Network output, chunk 0 (limit 1e-4) | **2.25e-3** | 2.94e-6 | 2.94e-6 |
| Normalized stem (limit 1e-3) | **1.25e-3** | 1.67e-6 | 1.66e-6 |
| 16 kHz vocals (limit then 1e-2) | **2.571e-2** | **2.570e-2** | **2.570e-2** |
| Wall time | 14 s | 14 s | 78 s |
| Peak GPU-wide memory | 3633 MiB | 3679 MiB | 2511 MiB |
