# LongCat DiT stage reference

Use `meituan-longcat/LongCat-Video` at `58eb336edc5c8c63389838727e40b8c18434e54e` with CPU Torch ≥2.6,
einops, safetensors and NumPy. Two random blocks, hidden 128, four heads, caption 48, adaLN 64 and five valid
tokens of seven. Torch SDPA replaces Flash. Diffusers is stubbed.

From the root with `REPO` set to the pinned clone and `OUT` to a scratch directory, run

```bash
python tests/python-reference/longcat_dit/dump_longcat_dit.py --repo "$REPO" --out "$OUT"
HARTSY_LONGCAT_DIT_DIR="$OUT" dotnet test tests/HartsyInference.Diffusion.Tests \
  --filter FullyQualifiedName~LongCatDitReferenceParityTests
```

`ckpt/` contains two shards and config. `meta.json` describes little-endian F32 stage files.
Compare cumulative and reference-fed blocks in `parity-report.txt` at relRMS 1e-5 (RoPE tables 1e-6).
Cross-attention probes cover noisy rows only. Missing dumps skip the test.

Cases cover T2V, one-frame I2V, two-frame continuation and Avatar reference attention with skip window,
fallback or single conditioning frame. Audio cross-attention is excluded.
