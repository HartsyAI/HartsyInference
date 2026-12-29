# LTX-2 convolutional decoder reference

[ref_dump.py](ref_dump.py) runs ComfyUI's `causal_video_autoencoder.Decoder` on CPU.
Set its hard-coded `COMFY` and `CKPT` paths in a local copy. Run one decoder per process to isolate temporal caches.
The original `LtxVideo2ConvVaeReferenceLayerDiffTests` consumer is absent.

```bash
python ref_dump.py /tmp/refA
python ref_dump.py /tmp/refB --misconfig
```

Use A for correctness. B reproduces the historical reflect-padding and upsampler residual settings.
`--reflect` and `--residual` isolate one flag each. Wrong padding diverges at `conv_in`, hiding later errors.

- Read the checkpoint's `__metadata__`. The version-2 defaults have different residual counts and timestep conditioning.
  Keep strict loading and check inferred block counts for gaps.
- Cast both sides to F32 and use `3,6,4` latent geometry to expose H/W swaps and exceed reflect padding.
- Mark each convolution owner with `mark_conv3d_ended` and pass `causal=False`. Otherwise the trailing replicate
  frame is missing. Compare stage dumps using `shapes.json`.
