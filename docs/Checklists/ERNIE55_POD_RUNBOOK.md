# ERNIE-5.5-Flash-Base CUDA smoke test

Check index coverage and finite, nonconstant logits for five input IDs and one decode step.
See [reference comparisons](ERNIE55_REAL_WEIGHTS.md) for numerical evidence.

## Before spending

Confirm budget, region and intended use against `ernie-5.5-flash-base-model-license-v1.0`
(1.11, 2, 4.3, 5.3). The catalog records exclusions for the EU, UK and South Korea,
and separate authorization for commercial use above US$50M annual revenue.

- Use one SM80+ GPU, 24,576 MiB free, no competing compute processes, driver 580+.
  A container can hide other processes. Check free VRAM too.
- Install .NET 10 SDK, git, curl, `hf` and `nvidia-smi`. Mount a same-region volume
  at `/workspace` with 400 GB available. A second cache copy can push usage past
  577 GB. Keep tokens out of logs and the checkout.
- Use `baidu/ERNIE-5.5-Flash-Base` at `028544b2ffceea189b2d8768ed2b9d09b06f2343`.
  Before transferring, confirm the local `hf` version lists shards and JSON with both
  include flags. On an existing volume omit download.

```bash
set -euo pipefail
export ERNIE_CKPT_DIR=/workspace/ERNIE-5.5-Flash-Base
export ERNIE_RUN_DIR="$PWD/ernie55-run-$(date +%Y%m%d-%H%M%S)"
pod=scripts/ernie55_pod_run.sh
bash "$pod" preflight
hf download baidu/ERNIE-5.5-Flash-Base --dry-run \
  --revision 028544b2ffceea189b2d8768ed2b9d09b06f2343 \
  --local-dir "$ERNIE_CKPT_DIR" --include "*.json" --include "*.safetensors"
# Only after the license and file checks
ERNIE_CONFIRM_LICENSE=1 bash "$pod" download
ERNIE_VERIFY=sha256 bash "$pod" verify
bash "$pod" ptx-check
```

Expect 128 indexed shards, index and config (130 manifest files, 288,448,161,526 bytes).
Hash LFS files once per volume. Config is size-only. The PTX stage checks the built
`fp8_block_linear.ptx`, `mul_mat_vec_f16_bf16_f32.ptx` and `lm_f32.ptx` payloads.

## Run from the same shell

The script's `test` and `all` select a four-test class but expect two passes and the old
timing prefix. Select the two smoke tests explicitly in a fresh environment.

```bash
export ERNIE_REAL_DIR="$ERNIE_CKPT_DIR" ERNIE_REAL_DEVICE=cuda ERNIE_REAL_TOKENS=1,2,3,4,5
bash "$pod" gpu-check
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$ERNIE_RUN_DIR/vram_mib.log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
dotnet test tests/HartsyInference.Engine.Tests \
  --filter "FullyQualifiedName~Ernie5RealCheckpointTests.Real_IndexMapsEveryKey|FullyQualifiedName~Ernie5RealCheckpointTests.Real_PrefillAndDecode_ProduceFiniteLogits" \
  --logger "console;verbosity=normal" 2>&1 | tee "$ERNIE_RUN_DIR/test.log"
kill "$monitor"
trap - EXIT
```

Require exactly two passes, zero failures or skips and an `ERNIE real run on cuda` line
with precision, load, prefill, decode and argmax. Preserve test and verification output,
sampled VRAM peak, host RSS if measured, commit, region, image, GPU, driver and CUDA.
Terminate the pod after collecting results. Account for separate volume billing.
