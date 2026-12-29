# ERNIE-5.5 per-layer reference comparison

Check model outputs against a CPU torch forward, one layer at a time. Use [pod setup](../../docs/Checklists/ERNIE55_POD_RUNBOOK.md) for the checkpoint and [real-weight evidence](../../docs/Checklists/ERNIE55_REAL_WEIGHTS.md) for interpretation. Use the same revision on both sides.

## Strict check

`reference.py` writes layer arrays and `meta.json`. `compare.py` stitches the engine's `.f32` prefill and decode blocks. Require layers 0–42, contiguous positions without overlap, matching token IDs (`tokens.json`), matching argmax (including `choices.json` where available), and cosine ≥0.999 overall and at every position. The engine's count of fed IDs matching its own choices measures a different property.

Use fresh dump folders. The engine overwrites matching filenames but leaves longer runs' extra positions behind. Filter to the single forward test below to avoid other tests sharing its dumps.

```bash
set -eo pipefail
export CKPT=/workspace/ERNIE-5.5-Flash-Base
export TOKENS=1,2,3,4,5
export RUN=$(mktemp -d /workspace/ernie-ref-XXXXXXXX)
```

### Decode parity

Five prompt tokens and eight forced inputs exercise offset RoPE, HCA/DSA caches, single-token MoE and the head.

```bash
export FEED=2551,7479,2811,1230,2810,4357,1298,36326   # any ids work; these are the 2026-11-16 run's (see below)
ERNIE_DUMP_LAYERS="$RUN/engine-decode" ERNIE_REAL_DIR="$CKPT" ERNIE_REAL_DEVICE=cuda ERNIE_REAL_RESIDENT=1 ERNIE_REAL_TOKENS="$TOKENS" \
  ERNIE_REAL_DECODE_FEED="$FEED" dotnet test tests/HartsyInference.Engine.Tests \
  --filter "FullyQualifiedName~Ernie5RealCheckpointTests.Real_PrefillAndDecode_ProduceFiniteLogits" \
  --logger "console;verbosity=normal" 2>&1 | tee "$RUN/engine-decode.log"
python tools/ernie5-reference/reference.py --ckpt "$CKPT" --tokens "$TOKENS,$FEED" --out "$RUN/reference-decode" --logits 2>&1 \
  | tee "$RUN/reference-decode.log"
python tools/ernie5-reference/compare.py --ref "$RUN/reference-decode" --engine "$RUN/engine-decode" --threshold 0.999 --strict \
  --expect-layers 43 --expect-tokens 13 2>&1 | tee "$RUN/compare-decode.txt"
```

On 2026-11-16 (4090, `580cd2a7d`), all 43 layers passed at every position and both final choices were 1232. [Original check and limits](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ernie5-reference/README.md#L147-L169).

### Long-input parity

Use 2,300 prompt tokens to pass the 128 + 2,048 DSA selection boundary. Eight further inputs complete an HCA group at position 2,303. Budget for nearly all weights to be read and ~1.4 GB for F32 DSA scores.

```bash
export LONG=$(python -c "print(','.join(str(1000 + (37 * i) % 90000) for i in range(2300)))")
export FEED=2551,7479,2811,1230,2810,4357,1298,36326
ERNIE_DUMP_LAYERS="$RUN/engine-long" ERNIE_REAL_DIR="$CKPT" ERNIE_REAL_DEVICE=cuda ERNIE_REAL_RESIDENT=1 ERNIE_REAL_TOKENS="$LONG" \
  ERNIE_REAL_DECODE_FEED="$FEED" dotnet test tests/HartsyInference.Engine.Tests \
  --filter "FullyQualifiedName~Ernie5RealCheckpointTests.Real_PrefillAndDecode_ProduceFiniteLogits" \
  --logger "console;verbosity=normal" 2>&1 | tee "$RUN/engine-long.log"
python tools/ernie5-reference/reference.py --ckpt "$CKPT" --tokens "$LONG,$FEED" --out "$RUN/reference-long" --logits 2>&1 \
  | tee "$RUN/reference-long.log"
python tools/ernie5-reference/compare.py --ref "$RUN/reference-long" --engine "$RUN/engine-long" --threshold 0.999 --strict \
  --expect-layers 43 --expect-tokens 2308 2>&1 | tee "$RUN/compare-long.txt"
```

The 2026-11-16 run (4090, `2317bb2e3`) **failed strict parity** despite both final choices being 1232. Layers 0–6 passed. A layer 7 routing near tie at position 1,919 preceded 22 failing positions.

Run `--explain` for the first drop and top-k gaps. Keep the strict result. `--choice-margin` downgrades close argmax differences. `--tie-margin` and `--router-tie-margin` optionally exclude indexer and router near ties from position checks. Report excluded counts and [diagnostic limits](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ernie5-reference/README.md#L190-L209).

## Reference assumptions

- `baidu/ERNIE-5.5-Flash-Base` at `028544b2ffceea189b2d8768ed2b9d09b06f2343`. Load selected experts and dequantize FP8 in 128×128 blocks.
- `baidu/vLLM-ERNIE` at `b8414da6b703579814c2009c5a63bac101916bbe` and vLLM `v0.32.0` govern mHC, sinks in the denominator, DSA top-k before the window and BF16 VHA folding.
- `deepseek-ai/DeepSeek-V4-Flash` at `60d8d70770c6776ff598c94bb586a859a38244f1` informs compression and activation quantization. Pool with APE bias, normalize and rotate at group start. A latent becomes visible at group end. Apply Hadamard and FP8 with UE8M0 per 128 indexer values (`--indexer-quant f32` disables rounding).

## Not covered

No MTP or overlapping compressor. Pooled latents stay F32. Cache rounding and BF16 Hadamard outputs are approximate. Index scores use a torch weighted sum of rectified dot products in place of DeepGEMM. Head normalization, contiguous groups and shared expert placement include inferences. See [derivations and limitations](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ernie5-reference/README.md#L15-L83).

## Offline checks

```bash
python -I tools/ernie5-reference/test_compare.py
python -I tools/parity/test_compressed_kv.py
python -I tools/parity/test_quant_sim.py
```

For a synthetic checkpoint (~0.9 GB) use a new scratch directory and force the same three decode inputs on both sides.

```bash
S=$(mktemp -d)
ERNIE_WRITE_SYNTHETIC_DIR="$S/ckpt" dotnet test tests/HartsyInference.Engine.Tests --filter "FullyQualifiedName~Ernie5ReferenceFixtureTests"
python tools/ernie5-reference/reference.py --ckpt "$S/ckpt" --tokens 1,2,3,4,5,6,7,8 --out "$S/ref" --logits
ERNIE_DUMP_LAYERS="$S/eng" ERNIE_REAL_DIR="$S/ckpt" ERNIE_REAL_DEVICE=cpu ERNIE_REAL_TOKENS=1,2,3,4,5 ERNIE_REAL_DECODE_FEED=6,7,8 \
  dotnet test tests/HartsyInference.Engine.Tests --filter "FullyQualifiedName~Ernie5RealCheckpointTests.Real_PrefillAndDecode_ProduceFiniteLogits"
python tools/ernie5-reference/compare.py --ref "$S/ref" --engine "$S/eng" --strict --expect-layers 3 --expect-tokens 8
```

Use [small-window overrides](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ernie5-reference/README.md#L240-L264) to reach compressor and index selection with fewer tokens.
