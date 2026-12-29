# Qwen4-35B-A3B CUDA campaign

Use [model status](MODEL_STATUS_LLM.md#qwen4-35b-a3b) and [device comparisons](Parity/Qwen4.md)
for individual runs. GPU, chat, image and llama.cpp results exist. The entire gated campaign
has yet to pass as one run. Agree on spend, time limits, optional comparisons and thresholds
before renting. Explain any later gate change in the results.

## 1. Resources

Use a cheap host with Bash, git, curl and sha256sum to fetch onto a global volume mounted at
`/workspace`. Start the GPU pod after fetch completes. Run code and load weights from the local
container disk. The shared volume can lack execute permissions and atomic rename.

- Two RTX 4090s (24 GB each) split the ~31 GiB Q4_K_M baseline. Two 80 GB cards allow a
  single-device baseline. Use driver 580+, CUDA 13 devel, PyTorch, nvcc and cmake.
- Plan for 64 GB host RAM, 120 GB local disk (170 GB with Q8). BF16 adds 114 GB disk and
  needs ~110 GB free host RAM on 2×24 GB. FP8 adds ~60 GB and needs SM89+.
- Budget 3–4 hours for `all` and at least an extra hour per optional arm. These are estimates.

## 2. Setup

Use the same public commit on each pod. Set `REV` to the branch or SHA under test.

```bash
cd /root
git clone https://github.com/HartsyAI/HartsyInference.git && cd HartsyInference
git checkout --detach "${REV:?set the revision}"
git rev-parse HEAD
```

On the GPU pod also run

```bash
curl -fsSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 10.0 --install-dir /root/.dotnet
export PATH=/root/.dotnet:$PATH DOTNET_ROOT=/root/.dotnet
python3 -m pip install numpy huggingface_hub
command -v cmake nvcc
```

## 3. Run

On the fetch host, use `QWEN4_FETCH_Q8=1` too if testing Q8. The `unattended` command
**deletes its own pod**. Use only for a disposable Runpod instance.

```bash
QWEN4_MODELS_DIR=/workspace/Models QWEN4_RESULTS_DIR=/workspace/qwen4-results QWEN4_DEADLINE_MIN=90 \
  bash scripts/qwen4_pod_run.sh unattended fetch
```

On the GPU host run interactively and save results before termination.

```bash
export QWEN4_MODELS_SOURCE=/workspace/Models QWEN4_RESULTS_DIR=/workspace/qwen4-results
bash scripts/qwen4_pod_run.sh all
# Optional comparisons in the same run folder
QWEN4_HF=bf16 bash scripts/qwen4_pod_run.sh hf-reference
bash scripts/qwen4_pod_run.sh q8
bash scripts/qwen4_pod_run.sh collect
```

`QWEN4_HF=fp8` selects the FP8 reference. For Q8 on 2×24 GB set
`QWEN4_LLAMA_N_CPU_MOE` to keep experts on CPU. Start at 16 layers (estimate).

## 4. Stages and pins

- `preflight localize build download ptx-check gpu-lane llama` checks idle devices and
  expected placement, copies weights, builds Release net10.0, verifies SHA-256 and size
  of all three shards and the mmproj, checks PTX and tests, then builds llama.cpp.
- `probe compare tokenizer chat split offload cli api` records logits, placements, test
  results and timings. `collect` writes `summary.txt` and a tarball excluding raw logits.
  Keep `QWEN4_RUN_DIR` fixed across reruns. `speed` is a separate one-GPU benchmark.
- Record `QWEN4_LLAMA_REF` (defaults to master) and its resolved SHA. The build must load
  `qwen4exp`. Check model pins in [the runner](../../scripts/qwen4_pod_run.sh).

| Input | Revision |
|---|---|
| ggml-org/Qwen4-35B-A3B-GGUF | `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11` |
| Qwen/Qwen4-35B-A3B | `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` |
| Qwen/Qwen4-35B-A3B-FP8 | `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c` |
| Transformers | `c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c` |

## 5. Gates

Teacher-force the engine and optional HF reference on llama.cpp's greedy IDs for prose,
chat, code and Japanese. Average KL in nats over 32 steps. Ignore top-1 flips with
reference margin <0.1 nats. Top-20 KL groups the remaining vocabulary into one bucket,
a lower bound on full KL.

| Comparison | Pass |
|---|---|
| Engine vs llama.cpp per prompt, Q4 and optional Q8 | Top-1 ≥0.95 and top-20 KL ≤0.02 |
| Cached vs recomputed, per prompt | Full KL ≤0.01 |
| Split vs baseline | Full KL ≤0.01 |
| Offload vs resident, single GPU and split | Full KL ≤0.02 |
| Optional HF release | Engine top-20 KL ≤1.5 × llama.cpp top-20 KL + 0.01 |
| GPU lane | No failures or CUDA skips, including two-device cases |
| Tokenizer | All 21 ID sequences identical, plain text round-trips |

Require every chat, CLI, API and placement check to pass.

- Chat must name Canberra with thinking off, support thinking on, multi-turn system prompts
  and nonempty replies. Stream pieces must match the final result.
- Require two stages for planned `Split` and explicit `cuda:0+cuda:1`. Leave 20,480 MiB
  free with only GPU 0 visible and require automatic `Offload`. Leave 12,288 MiB per GPU
  to require split plus expert offload.
- CLI covers ID, path, low effort, system prompt, seeded sampling twice, long file and split.
  CLI and API must name the grey 64×64 input colour.
- API covers streaming, thinking, effort, concurrency, 8k and 32k probes. Require measured
  total growth ≤512 MiB over 20 requests and ≥20,000 MiB reclaimed by `/admin/memory/free`.
  Inspect readings manually. Missing samples can leave the soak check green.

Report TF32 differences, first greedy divergence, llama.cpp's own rescoring floor,
sampling repeatability, reasoning, throughput and peak VRAM separately. For cache errors
inspect carried state at the first KL jump. For offload inspect probe residency statistics.
If placements agree but llama.cpp differs, compare HF and Q8. Tokenizer failures invalidate
consumer checks while raw-ID comparisons remain useful.

## 6. Billing and results

For unattended GPU runs use `bash scripts/qwen4_pod_run.sh unattended`. The runner copies
results to `QWEN4_RESULTS_DIR/<run id>` and requests pod deletion even on deadline
(`QWEN4_DEADLINE_MIN=360`). The default stage timeout is 120 minutes.
Keep credentials out of logs. Exposing `QWEN4_STATUS_PORT` makes the run directory public.

Monitor independently every ten minutes. End pods on completion, exit, restart loop,
a stalled stage beyond its limit or deadline. Verify copied results. Retain or delete
billed storage as authorized. Save logs without logits in
`benchmarks/results/<date>_qwen4_pod_<gpu>/`. Record both commits, GPU and measured gates
in the linked status and parity files. Catalog promotion is a separate decision.

For Linux soaks, `MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072` reduced host RSS
growth from 97 to 25 MiB/h over 898 requests in three hours.
