# LongCat sparse attention reference

Use NVIDIA CUDA, Torch 2.6.0 cu124 and `$REPO` at the revision in [the dumper](dump_longcat_bsa.py).
Run from the root. `--vectors` rewrites CPU fixtures. Omit it to generate only full output, selection and report files.

```bash
python tests/python-reference/longcat_bsa/dump_longcat_bsa.py --repo "$REPO" --out "$OUT" \
    --vectors tests/HartsyInference.Core.Tests/Backends/BlockSparseAttentionVectors.cs
HARTSY_LONGCAT_BSA_DIR="$OUT" dotnet test tests/HartsyInference.Core.Tests --filter FullyQualifiedName~BlockSparseAttention
```

Set `HARTSY_LONGCAT_BSA_DIR` for full-element parity. Keep `$OUT` outside the checkout.
