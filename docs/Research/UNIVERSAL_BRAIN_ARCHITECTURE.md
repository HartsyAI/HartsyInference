# Universal Brain (Meta FAIR): EEG encoder

A research encoder: it turns a brain recording into tokens. It is **not a medical device** and its output is not a diagnosis, a
measurement of a person, or advice. The weights are **CC-BY-NC-4.0 (non-commercial)**; running them locally for research is fine, hosting
them on hartsy.ai or any paid service is not covered.

## Pins

| What | Value |
|---|---|
| Weights | `facebook/universal-brain-base` @ `dacd78fe5461a94a094c3fbba84858eff74de3a7`, `model.safetensors` (521,567,528 bytes, F32, sha256 `43ff00ec…ad83`) and `config.json` (sha256 `e60b67f7…21b8fb`) |
| Code | `facebookresearch/universal-brain` @ `8bb91c7d`; the encoder modules come from the neuroai monorepo `48fad9f85bcaa8b83b753b1a9a8be2677099e33f` and torchtitan v0.2.2 |
| Licence | CC-BY-NC-4.0 |
| Catalog row | `universal-brain-base` (`Modality.Signal`, folder `Signal/universal-brain-base`) |

## What runs

One window of `C` channels at 200 Hz (padded with zeros to a multiple of 100 samples) becomes one 768-wide token per channel and 100-sample
patch (0.5 s), plus four register tokens:

1. **Patch CNN** (`Models/UniversalBrain/UniversalBrainPatchCnn`): four `Conv1d` (kernels 9, 7, 3, 3, strides 5, 4, 2, 2, 128 channels) each with
   `GroupNorm(8)` and exact GELU, flattened (256) to a linear layer of width 768.
2. **Channel position**: a Fourier embedding of the channel's `[x, y, z]` (MNI305 metres, coordinate scale 5, 128 frequencies from the checkpoint,
   `[sin, cos]` per coordinate, three coordinates = 768). All-zero coordinates take the learned unknown-position vector; all `-0.1` marks a padding
   channel, which makes no tokens.
3. **Time**: `[sin, cos]` of the token's centre second (`k / 2 + 0.2475`) over 384 frequencies from the checkpoint, then the modality vector.
4. **Encoder**: tokens in channel-major order, four register tokens appended, 12 bidirectional pre-norm blocks (RMSNorm 1e-5, 12 heads of 64,
   no biases, SwiGLU hidden 2048, no position code) and a final RMSNorm. Only valid tokens attend; a window of all zeros has no valid tokens.

The released preprocessing runs first, over the whole recording (`Audio/Dsp/Filtering/RecordingFilter`, MNE-parity): notch at 50 and 60 Hz and
their harmonics, 0.1 to 75 Hz band-pass (zero-phase FIR, so a recording must be longer than about 33 s), resample to 200 Hz, robust scaling
(median, inter-quartile range). Windows are then cut (8 s by default, as in pretraining; the time embedding is relative to the window) and clamped
to ±20. Windows start every hop (the window length by default); when a tail shorter than a window is left, one more window **ends with the recording** and
overlaps the one before. That tail window is **our choice**, not upstream's rule: in pretraining upstream drops an incomplete window, and its extractor pads a window that runs past the end with
zeros (a window at 56 s of a 61 s recording holds 5 s of data and 3 s of zeros). Ours holds real data only (53 s to 61 s) and equals upstream's window for a start at
53 s, and no sample goes unencoded. So a parity figure for that window shows the encoder agreeing on our cut, not that upstream cuts the same way. A window holds at most 8192
tokens (channels x patches), a result at most 2^28 values; larger requests are refused before any work.

## Surfaces

- Library: `engine.Signals.EmbedAsync(spec, new SignalEmbedRequest { SampleRateHz, Channels, Positions, ... })`.
- CLI: `hartsy signal eeg.npy --sample-rate 160 --positions positions.npy -m universal-brain-base` (a `.npy` of channels x samples in volts; writes
  `eeg-0001.npy` with the tokens `[windows, channels, patches, 768]` and `eeg-0001.registers.npy`).
- API: `POST /v1/native/signal/embed`; tokens come back as base64 float32 with their shapes.

## Scope: what is not built

- Only **EEG**. MEG, iEEG, fMRI and fNIRS are refused by name (`NotSupportedException`; the API answers 501) with the reason: their tokenizers have other input
  layers, extractors and position conventions that were not ported.
- No file readers (EDF, FIF, MNE objects, CIFTI): the input is an array. `tools/parity/universal_brain_edf_to_npy.py` shows one way to get it from a continuous EDF.
- No electrode-name to position table: the caller supplies positions (or none, and every channel takes the unknown-position embedding).
- Upstream's flash varlen attention on CUDA runs in BF16; this port runs F32, so it was compared with upstream's CPU (SDPA) branch only.
- Float16 cache storage and MNE's IIR and annotation paths are not reproduced.

## Evidence

See `PARITY_VERIFICATION.md` (Universal Brain rows): the filters against MNE 1.13.2 (160, 256 and 1000 Hz recordings), every encoder stage against the upstream
modules (the release checkpoint, and a small random one that CI runs), and one real 61 s recording, **all eight of its windows**, through the whole pipeline against
upstream's own preprocessing plus the upstream modules. All of it is **CPU, float32**, except the CUDA check: On an RTX 3060 (CUDA, default TF32) the 8 windows of the same recording take 55-103 ms each after the first and peak at 1.3 GB of device memory; their tokens differ from the CPU's by 7.2e-4 relative RMS (TF32 and cuDNN convolution: on the tiny checkpoint with exact GEMM and cuDNN off the stages match upstream to 1.6e-6).

The preprocessing reference is not a transcription: `tools/parity/universal_brain_neuralset_prep.py` runs neuralset 0.5.0's `EegExtractor._preprocess_raw` (from PyPI,
configured from the release's `config.json`, on MNE 1.13.2) in the `hartsy-ref:universal-brain` image. Its version is not the monorepo commit the encoder
modules come from; the modules and the extractor agree on the settings in `config.json`, and the output matched the earlier hand transcription to 4e-9.
The channel positions in the reference come from upstream's route (a `standard_1005` montage through `fsaverage_head_to_mni`; `tools/parity/universal_brain_positions.py`
does it without the image). The engine has no electrode table: the caller supplies positions, in MNI305 metres, from whichever template they use. Two standard templates
differ by centimetres (17 mm at the largest of 64 channels between `standard_1005` and MNE's `fsaverage_1005.tsv`), so positions from another template give slightly different
tokens; that is the caller's choice, not an error in either.
