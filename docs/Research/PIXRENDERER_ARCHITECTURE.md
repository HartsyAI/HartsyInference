# PixRenderer streaming

The [publisher implementation](https://github.com/Enderfga/PixRenderer/tree/573aeb6800fb990bac25380843b2f290cd4667fd/pixrenderer)
and [checkpoint](https://huggingface.co/Enderfga/PixRenderer/tree/92099874e25272a07c62406d8531c301e4859f21)
are pinned separately. The publisher uses Apache 2.0. No weights are packaged.

## Files validated against the streaming checkpoint

| Component | Tensor count | Elements | Format |
| --- | ---: | ---: | --- |
| streaming/transformer, three shards | 404 + 403 + 21 | 5,075,076,096 | BF16 |
| streaming/structure_encoder | 92 | 5,469,488 | BF16 |
| encoders/appearance_encoder | 86 | 11,943,376 | BF16 |
| streaming/readout | 68 | 26,744,246 | F32 |

Pass the publisher directory or one consolidated safetensors path to the service. A directory holding
`pixrenderer-bf16.safetensors` also works. When it holds both formats, pass the file path explicitly.
The consolidated layout prefixes each original tensor name with its component and a dot.
All three transformer shards use `transformer.`. The other prefixes are `structure_encoder.`,
`appearance_encoder.` and `readout.`. Preserve the original dtypes. Keep the umT5 text encoder separate.

Use [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/921dbaf3f1674a56f47e83fb80a34bac8a8f203e)
umT5-XXL with its tokenizer. The renderer pads the resulting text features with zeros to 512 × 4096
before projecting to 3072 channels. The offline renderer, training checkpoints and high-resolution refiner are separate.

## Execution

* The streaming preset consumes RGB at 1280 × 704. Repeat the last frame through length 4n + 1 and trim the output.
  Encode nine frames at the start and twelve per subsequent block, with one to three latents in the final block.
  The causal structure encoder retains temporal state. Strength zero selects a learned null latent.
  With strength in [0.25, 1], mix in noise proportional to one minus strength.
* Use Wan patchification and the 30 Wan blocks with 24 heads of width 128 and a 14336-wide FFN.
  Each 48 × 44 × 80 latent yields 22 × 40 tokens. Add the learned role after projection.
  An optional appearance reference and a pinned first frame are mutually exclusive.
  The reference sits at rotary position zero. Paired structure and video tokens use positions 16 and up.
* The attention KV rewrite must preserve the reference and first block. Structure sees itself and the reference.
  Video sees both plus the first block, recent history and the current video. Commit clean video before the next
  structure pass. After position distance 38 rotate retained keys from their original values for long streams.
* The first block takes four intervals. Later blocks take four with nine recent latents or three with four in fast mode.
  Form the mean velocity map by contracting 128 triangle bases over each shifted interval. The head predicts
  2 × 2 × 48 values per token. Pinned frame time stays at zero at both ends.
* The pixel decoder reads the last hidden features directly. Retain the previous encoded frame across blocks
  for gated motion correction, then upsample twice with bilinear interpolation. There is no Wan VAE stage.

## Engine service

Pass an exclusively reserved CUDA backend to `PixRendererService` with the checkpoint directory and a
separate path to the BF16 Wan umT5 repack. To produce the latter, use `StreamingPickleRepack.Repack` on
`models_t5_umt5-xxl-enc-bf16.pth` from Wan revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e.
The original file's SHA-256 is `7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d`.
Preserve the original tensor names. No Python installation is required.

```csharp
PixRendererService renderer = new(backend, checkpointDirectory, textEncoderPath);
PixRendererRequest request = new()
{
    Prompt = "An orange ball rolling across a studio floor",
    Structure = drivingRgbFrames,
    Seed = 42,
};
renderer.Render(request, frame => SaveRgb(frame.Index, frame.Rgb), cancellationToken);
```

The synchronous callback receives one RGB24 frame at a time in presentation order. Supply one to 161
frames at 1280 × 704, all with the same geometry. The clip length is bounded to the checkpoint's 41-latent
training window. The service uses the supplied card's launch geometry for noise. It streams the text
encoder and keeps attention history in host memory at half precision. Full blocks retain up to 31 frame
slots, around 9.36 GiB across all 30 layers. Allow additional RAM for the checkpoint file cache and input.
Offline weights, longer streams, video transport and the 4K refiner are outside this service.

## Comparison protocol

Use the same prompt, input pixels, noise and schedule. Compare the projected reference, encoded structure,
first velocity, clean latents and decoded pixels separately. Include a partial block and a ring wrap.
Report text, prefill and rendered blocks separately, including device, precision and any offload.
A schedule or component check alone cannot establish end-to-end generation parity.
