# DeFormer stereo separation

The local FX service reads the original [DeFormer checkpoints](https://huggingface.co/facebook/DeFormer/tree/5e8783ca563f997dc697bc10c0241a1e42d63ee7) under CC BY-NC 4.0. Check your permission for the intended use. Packages include neither the weights nor an automatic downloader. The loader verifies the byte count and SHA-256 before opening the model tensor dictionary with the corresponding loader. The Hartsy safetensors files contain only the FP32 tensors from the release `model` dictionary, preserving every tensor name, shape and bit (385 for S and 517 for M).

| Model | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| S | deformer_s.pt | 184163829 | b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718 |
| S | deformer_s.safetensors | 184081160 | 5f714a325c6203063590fa7da1ca8a4fbf872c2c594c7abdf2fd4d68d9068855 |
| M | deformer_m.safetensors | 609997256 | 90bcc58bb99b35badee981a64f4ead06ebdcf261f164adbf1733e3557a777be3 |
| M | deformer_m.pt | 610106807 | 71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae |

## Local separation

`hartsy fx separate clip.wav -m deformer:deformer_s --model-path /absolute/path/deformer_s.safetensors -b cuda -o output`
uses the small variant. Change both variant and file for M. HTTP `POST /v1/native/fx/separate` takes
a server-local absolute path and base64 WAV.

`IFxService.SeparateAsync` returns a dictionary of stereo 44.1 kHz WAVs. Editors with stereo float samples at 44.1 kHz can use `SeparateLocal` with a variant from `ModelCatalog.StemSeparators`. Match each output by index to the variant's source list. Both variants return drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx and strings in that order.

## Computation

Each 176,400-sample window is padded to 177,152 samples. Centered, reflected analysis uses an orthonormal 4096-point transform, a rectangular window and a 1024-sample hop. The four real and imaginary channel planes have 2049 bins and 174 frames. The band convolution stages reduce the frequency dimension to 616 and then 186. S uses six blocks of width 512. M uses twelve of width 768. The encoder features and the joint 12-slot state stay available while the decoder processes one source at a time. Attention batches contain complete groups. Splitting the attended sequence would change the result.

For short clips the last input samples are zero padding. For longer inputs the final full window ends at the last sample. The default stride is 88,200 samples. Synthesis weights use a periodic Hann floored at 0.01, divided by the actual sum at each sample. This removes gain changes on partial overlaps. The output buffers grow with clip length. One hour of stereo float output for all twelve stems alone needs about 14.2 GiB. Allow additional headroom for decoding, intermediate activations and any encoded output.

The bottleneck MLP processes each row independently. On CUDA it runs immediately after frequency attention, before the group returns to the host. Three groups of 12 slots and 186 bins fit in one batch of 6,696 rows. This keeps the attention sequence intact and removes one round trip per block for the slot state. The CPU and Vulkan paths run the MLP on contiguous rows after the frequency pass. Compare both S and M on identical hardware and inputs before drawing conclusions about speed or waveform differences.

## Reproducing the numerical check

The reference was [facebookresearch/DeFormer at 4799017](https://github.com/facebookresearch/DeFormer/tree/479901744958475bca09d0c1e52ae088752fb056) with PyTorch 2.6.0+cu124 on an RTX 3060. Use a single input from `numpy.random.default_rng(7).standard_normal((1, 2, 176400), dtype=numpy.float32) * 0.05`. Write the contiguous little-endian float array to `DEFORMER_INPUT`. Run the upstream analysis, encoder, bottleneck and decoder in FP32 with autocast and TF32 disabled. Split independent time and frequency attention rows into groups of four, MLP batches by slot and fusion rows into groups of 16. Decode each slot against the same encoder skips. Concatenate the 12 spectra and move them to CPU for the upstream inverse. Trim to 176,400 samples and write the contiguous array in source, channel, sample order to `DEFORMER_REFERENCE`.

Set `DEFORMER_CHECKPOINT` to the original file and `DEFORMER_DEVICE=cuda`. Run `dotnet test tests/HartsyInference.Audio.Tests -c Release -f net10.0 --filter FullyQualifiedName~DeFormerRealWeightsTests`. For the WAV route set `DEFORMER_SPEECH` to the absolute path of the engine test fixture `Fixtures/Haru122b/en_breakfast_24k.wav`. Repeat with the matching reference and checkpoint for the other variant.

| Check | S | M |
| --- | ---: | ---: |
| Minimum cosine over 24 channels | 0.999999239 | 0.999999446 |
| Maximum channel RMS error | 2.833e-6 | 3.016e-6 |

Require finite nonzero signals, cosine ≥0.9999 and RMS ≤1e-5 per channel. Zero imaginary DC and Nyquist
before inverse FFT. The first S channel agreed with NumPy within ~1e-8 on CPU, but CUDA differed by up
to 0.000328 without this step. The fixture excludes BF16, perceptual quality and throughput.
