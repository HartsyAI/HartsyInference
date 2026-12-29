# LTX-2.5 diffusion decoder reference

[ref_dump.py](ref_dump.py) runs ComfyUI `NADiffusionDecoder` on saved latent and noise, emitting raw F32 stages and
`shapes.json`. Set its hard-coded `COMFY` and `CKPT` paths in a local copy. Run with the matching ComfyUI environment.

```bash
python ref_dump.py /tmp/refdump
python ref_attn.py /tmp/refattn /tmp/refdump
```

The second command adds first-attention internals and stage-0 block outputs. The old
`LtxVideo25ReferenceLayerDiffTests` consumer is absent. Compare the saved inputs and stage taps directly.
For window starts, [na3d_rule.py](na3d_rule.py) runs against Kitchen on CPU without weights.

- Use `T_LAT,H_LAT,W_LAT = 3,8,4`. Equal axes hide swaps. Both axes below seven skip sliding-window behavior.
- Require zero missing keys and only `type_emb` unexpected. Random uninitialized weights invalidate the dump.
- Cast both sides to F32. BF16 on one side introduces an error floor near 1.6e-3.
