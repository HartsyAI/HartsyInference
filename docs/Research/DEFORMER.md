# DeFormer stereo separation

The local FX service reads the original [DeFormer checkpoints](https://huggingface.co/facebook/DeFormer/tree/5e8783ca563f997dc697bc10c0241a1e42d63ee7) under CC BY-NC 4.0. Check your permission for the intended use. Packages include neither the weights nor an automatic downloader. The loader verifies the byte count and SHA-256 before opening the model tensor dictionary with the corresponding loader. The Hartsy safetensors files contain only the FP32 tensors from the release `model` dictionary, preserving every tensor name, shape and bit (385 for S and 517 for M).

| Model | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| S | deformer_s.pt | 184163829 | b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718 |
| S | deformer_s.safetensors | 184081160 | 5f714a325c6203063590fa7da1ca8a4fbf872c2c594c7abdf2fd4d68d9068855 |
| M | deformer_m.safetensors | 609997256 | 90bcc58bb99b35badee981a64f4ead06ebdcf261f164adbf1733e3557a777be3 |
| M | deformer_m.pt | 610106807 | 71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae |

## Running with local files

Use `hartsy fx separate clip.wav -m deformer:deformer_s --model-path /absolute/path/deformer_s.safetensors -b cuda -o output`. For M change both the variant and the file. On the HTTP server, send a POST to `/v1/native/fx/separate` with an absolute path on the server and the input WAV encoded in base64.

```json
{
  "model": "deformer:deformer_s",
  "modelPath": "/absolute/path/deformer_s.pt",
  "save": false,
  "request": { "audio": { "format": "wav", "data": "<base64>" }, "overlap": 0.5 }
}
```

`IFxService.SeparateAsync` returns a dictionary of stereo 44.1 kHz WAVs. Editors with stereo float samples at 44.1 kHz can use `SeparateLocal` with a variant from `ModelCatalog.StemSeparators`. Match each output by index to the variant's source list. Both variants return drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx and strings in that order.

## Computation

Each 176,400-sample window is padded to 177,152 samples. Centered, reflected analysis uses an orthonormal 4096-point transform, a rectangular window and a 1024-sample hop. The four real and imaginary channel planes have 2049 bins and 174 frames. The band convolution stages reduce the frequency dimension to 616 and then 186. S uses six blocks of width 512. M uses twelve of width 768. The encoder features and the joint 12-slot state stay available while the decoder processes one source at a time. Attention batches contain complete groups. Splitting the attended sequence would change the result.

For short clips the last input samples are zero padding. For longer inputs the final full window ends at the last sample. The default stride is 88,200 samples. Synthesis weights use a periodic Hann floored at 0.01, divided by the actual sum at each sample. This removes gain changes on partial overlaps. The output buffers grow with clip length. One hour of stereo float output for all twelve stems alone needs about 14.2 GiB. Allow additional headroom for decoding, intermediate activations and any encoded output.

## Reproducing the numerical check

The reference was [facebookresearch/DeFormer at 4799017](https://github.com/facebookresearch/DeFormer/tree/479901744958475bca09d0c1e52ae088752fb056) with PyTorch 2.6.0+cu124 on an RTX 3060. Use a single input from `numpy.random.default_rng(7).standard_normal((1, 2, 176400), dtype=numpy.float32) * 0.05`. Write the contiguous little-endian float array to `DEFORMER_INPUT`. Run the upstream analysis, encoder, bottleneck and decoder in FP32 with autocast and TF32 disabled. Split independent time and frequency attention rows into groups of four, MLP batches by slot and fusion rows into groups of 16. Decode each slot against the same encoder skips. Concatenate the 12 spectra and move them to CPU for the upstream inverse. Trim to 176,400 samples and write the contiguous array in source, channel, sample order to `DEFORMER_REFERENCE`.

Set `DEFORMER_CHECKPOINT` to the original file and `DEFORMER_DEVICE=cuda`. Run `dotnet test tests/HartsyInference.Audio.Tests -c Release -f net10.0 --filter FullyQualifiedName~DeFormerRealWeightsTests`. For the WAV route set `DEFORMER_SPEECH` to the absolute path of the engine test fixture `Fixtures/Haru122b/en_breakfast_24k.wav`. Repeat with the matching reference and checkpoint for the other variant.

| Check | S | M |
| --- | ---: | ---: |
| Minimum cosine over 24 channels | 0.999999239 | 0.999999446 |
| Maximum channel RMS error | 2.833e-6 | 3.016e-6 |

The test requires nonzero energy, finite samples, cosine at least 0.9999 and RMS error at most 1e-5 for every channel. It uses the CPU inverse because the DC and Nyquist bins of the predicted spectrum can contain imaginary values. On the S first channel, the CPU inverse agreed with NumPy to about 1e-8 absolute error. The CUDA inverse differed by up to 0.000328 until both imaginary endpoints were zeroed. The engine uses the real inverse convention. With the original CUDA inverse, the minimum cosines were 0.98693 for S and 0.87185 for M. These measurements cover an FP32 numerical fixture. They do not establish equivalence to upstream BF16, music separation quality or real-time performance.
