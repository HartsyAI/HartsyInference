# Expert packs

```bash
hartsy moe pack model.gguf -o packs/model --dtype Q4_K
hartsy moe verify model.gguf packs/model
```

The CLI accepts Q8_0 (default), Q4_K, Q5_K and Q6_K. The [pack format](../src/HartsyInference.ModelAssets/MoePack/ExpertPackDTypes.cs)
also supports Q2_0. Convert stacked or fused GGUF projections one expert at a time.
Default identity uses GGUF geometry. To bind to [runtime topology](MOE_ARCHITECTURE.md#fingerprint),
pass its value to `--topology-fingerprint` when packing and `--expect-fingerprint` when verifying.

## Layout

- `experts.bin` holds 4 KiB-aligned records with gate and up [I,H], then down [H,I].
  Both widths must align to the dtype block size.
- `manifest.json` records format, fingerprint, H, I, dtype, count and each layer/expert/bank,
  offset, length and SHA-256.
- Finish only the expected key set. Rename the partial data, publish the manifest, then write
  `COMPLETE`. Readers reject incomplete packs. Writers refuse completed destinations.

## Verification

[Reader](../src/HartsyInference.ModelAssets/MoePack/ExpertPackReader.cs) validates metadata and bounds.
Keep mapped views within reader lifetime. Record checksums default on. CLI verification enables checks,
reports failures and prints relative RMSE and maximum absolute error. Check quantization error separately
from checksum success. A pack contains routed weights only.

Synthetic H=I=256, four experts against F32 — Q8_0 relative RMSE 0.38%, 3.76× smaller.
Q4_K 6.1%, 7.1× smaller. Recheck the actual checkpoint.
