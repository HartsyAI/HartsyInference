# RTX 4090 review of the first attention runs

External evidence at `/home/hartsy/evidence/attention-4090/run-20261115-a`, indexed by `INDEX-SHA256.txt`.
Transcript SHA-256 `a8ca7ca6ebcc8bf703de08c5173100b802a858f7ce75cdefdca0e02619948ec9`.
See [immutable arms](../gpu-agent-handoff.md). Raw results were reported remotely.

## Findings

- 45 semantic controls passed. Qwen completed 8,192/128 tokens with paged routing on both backends.
  P1 graph replay and output identity were observed. Two submitted requests only showed single-sequence decode.
- P2 Krea failed CUDA identity and matched on Vulkan. The gate document followed the first known difference.
  Keep the original criterion. See [diagnosis](pr02-semantic-progress.md) and [later Qwen decision](pr12-qwen-primary.md).
- Flash labels sometimes executed Dense. Those cells remain invalid. Preserve failed confirmations and separate five
  confirmation pairs from 15 inferential pairs. Wide intervals alone do not establish a regression.
- P1/B0 Qwen, request overhead, per-request peak VRAM and paged TTFT/decode were missing. Preserve OOM and eviction events.
- Kitchen recorded 34 Python pilots with unreviewed tolerances, two actual rejections and 125 unexecuted native cells.
  SANA-WM references and MOSS-VL assets were missing. Kimi reproduced a numerical failure on B0.

## Harness correction

The corrected tool enforces fixture route, dtypes, numerical assertion and grants before backend creation.
Register timed branches in advance. Local checks passed 203 Core CPU tests per target and 18 Python tests.
Default F32/F16/BF16 fixtures matched prior bytes. [Negative controls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr01-4090-review.md#L41-L58) establish rejection behavior only.
