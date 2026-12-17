# Qwen4-35B-A3B: pod run plan and runbook

This is the plan for the first end-to-end run of Qwen4-35B-A3B (`qwen4exp`, the ggml-org Q4_K_M GGUF) on a rented CUDA pod, and
the runbook for it. `scripts/qwen4_pod_run.sh` runs every stage below; each stage writes its logs and records to one run folder,
and `collect` summarizes them. **The campaign has not run as one gated run.** Pods have since run the GPU test lanes, real-weight chat, image chat, the speed runs and llama.cpp comparisons (2026-12-09 on a pre-series engine, one prompt; 2026-12-16 on the series head, two prompts). Where the model stands today is in the Qwen4 section of
[MODEL_STATUS_LLM.md](MODEL_STATUS_LLM.md); the open device question it should help settle is the Qwen4 step-8 divergence in
[PARITY_VERIFICATION.md](PARITY_VERIFICATION.md).

## 0. Decisions that are yours, before any spend

- **Approve this plan and the gates in section 5.** They are fixed before the run. A gate changed after a result is seen needs a
  written reason in the results.
- **The pods and the budget** (section 2): a cheap pod fetches the model onto a global volume once, then one pod with 2 × RTX 4090
  runs the campaign (about 3 to 4 hours, unmeasured; `QWEN4_DEADLINE_MIN` caps it at 6). Price it at rental time.
- **The optional arms.** `hf-reference` compares against the full-precision Hugging Face release (114 GB BF16, or 60 GB FP8) and is
  the only check against the original weights; `q8` separates quantization error from engine error. Both are recommended for this
  first run; neither is in `all`.
- **License.** Qwen4-35B-A3B and the ggml-org GGUFs are Apache-2.0; nothing is gated.

## 1. What the run covers

| Feature | Stage | Check |
|---|---|---|
| Real-weight logits against llama.cpp on the same GGUF | `llama`, `probe`, `compare` | Gated (section 5), four prompts (prose, chat-marked, code, Japanese), 32 teacher-forced steps each |
| Cached decode against a full recompute | `probe`, `compare` | Gated |
| Tokenizer (21 cases: whitespace, code, numbers, CJK, Arabic, Devanagari, emoji, chat markers on and off) | `llama`, `tokenizer` | Every id equal to llama.cpp's; plain text decodes back exactly |
| Chat through `TextService`: thinking off and on, multi-turn with a system prompt, streamed | `chat` | Thinking off names Canberra; no empty reply; the stream ends with a result chunk equal to its pieces |
| Layer split over two GPUs: placement `split` (the planner) and the composite key `cuda:0+cuda:1` (no planner) | `split` | Gated against the baseline logits (one GPU on 80 GB cards; on 24 GB cards the baseline is itself a split, so this checks the explicit placement and the composite key against it); the planner records `Split`; both run on two stages; the chat fact on the planned split |
| Expert offload (one GPU, and split + offload) under a VRAM ballast | `offload` | Gated against resident logits; with only GPU 0 visible, the default placement must choose `Offload` by itself (with a free second GPU it rightly prefers a split); the split under ballast must attach expert offloads |
| CLI `text`: catalog id, model path, thinking with low effort, system prompt, seeded sampling twice, a long prompt file, an image question, the split | `cli` | Each case passes (table in `cli/results.tsv`) |
| API `/v1/chat/completions`: non-streamed, streamed, thinking, `reasoning_effort`, two requests at once, an image question, 8k and 32k needle prompts, a 20-request soak, `/admin/memory/free` | `api` | Each check passes (`scripts/qwen4_api_check.py`); soak growth, every GPU together, at most 512 MiB; memory free gives back at least 20,000 MiB |
| CUDA kernels on tiny fixtures (parity, cached decode, packed Q8_0, numerics probe, the two-device split) | `gpu-lane` | No failure; no fact skipped for want of CUDA or of a second GPU |
| TF32 off against on | `probe`, `compare` | Reported only |
| Speed: engine prefill and decode against `llama-bench` on the same card | `probe`, `llama`, `api` | Reported only |
| Image input: a solid grey 64x64 image with the mmproj beside the model (the catalog layout) | `cli`, `api` | The answer names the colour (grey or gray); a refusal fails the case |
| Full-precision reference (optional) | `hf-reference` | Gated: the engine's distance to the release against llama.cpp's |
| Q8_0 quantization (optional) | `q8` | Gated like Q4_K_M |

**Not covered, because it is not built** (each is refused by name today; so is video input):

- **The Hugging Face safetensors route on the GPU** (`Qwen4MappedWeights` exists; `TextService` does not route it). FP8 and NVFP4
  checkpoints load only on the host reference, which refuses anything over 1 GiB.
- **Vulkan, MTP and speculative decoding, LoRA.** (Tool calling is built and covered by the chat protocol tests; the stages here do not call tools.)
- **Consumer cards.** The step-8 divergence was seen between an RTX 3060 and an RTX 4090; this run gives the reference that
  question lacked, but repeating the 3060/4090 comparison needs those cards (a later, separate run).

## 2. Pod spec

- **GPUs: 2 × RTX 4090** (24 GB each, compute capability 8.9). The Q4_K_M weights (about 31 GiB) fit neither card, so on this pod
  the default placement is a split over both: that is the baseline every gate compares against. With one card visible the model
  must offload, which is the `offload` stage's one-GPU case. `preflight` prints the placement it expects from the cards it finds.
  **Alternative: 2 × H100 or A100 80 GB**, where one card holds the model (the baseline is then one GPU) and the BF16 reference
  fits the GPUs.
- **Driver 580 or newer** (CUDA 13): the shipped PTX is ISA 9.0. Pick a host that reports CUDA 13 (Runpod's CUDA-version filter);
  `preflight` refuses an older driver.
- **Image:** a Runpod PyTorch image with a CUDA devel toolkit (nvcc and cmake build llama.cpp; PyTorch runs the ballast and the
  HF arm). .NET 10 is installed on the pod (section 3).
- **Host RAM: 64 GB or more**; the offload runs serve the streamed experts from host memory. The optional BF16 arm on 2 × 24 GB
  puts about 75 GB of the release in host RAM, so it needs about 110 GB free (the stage checks before it downloads).
- **Container disk: 120 GB** (the model copy 34 GB, the .NET SDK, build and NuGet cache, llama.cpp, the run folder); 170 GB with the
  `q8` arm, and 114 GB more for the BF16 arm. Everything runs from this disk.
- **Storage: one Runpod global volume** for the model files and the copied results, nothing else. It mounts in any data center at
  `/workspace`, but it is object storage: no permission bits (a build on it would not run), no atomic rename, a charge per request,
  and files written after a pod starts may not be visible inside it. So `fetch` writes the model to it from a cheap pod, the GPU pod
  starts after that pod has finished, and `localize` copies the model to the container disk before the first load.
- **The fetch pod:** anything with git and curl; it needs no GPU. Runpod's documentation describes global volumes on GPU pods: if
  the deploy page does not offer the volume on a CPU pod, use the cheapest single-GPU pod instead. It runs for about 10 to 20 minutes.
- **The `q8` arm on 2 × 24 GB:** the Q8_0 weights (about 46 GiB) do not fit the two cards with llama.cpp's buffers; set
  `QWEN4_LLAMA_N_CPU_MOE` (the layers whose experts llama.cpp keeps on the CPU; start at 16, not measured). Fetch its files on the
  fetch pod with `QWEN4_FETCH_Q8=1`.
- **Time.** `all` about 3 to 4 hours on 2 × 4090; `hf-reference` and `q8` add an hour or more each. These are estimates, not
  measurements; the run records each stage's time in `stages.tsv`.

## 3. Setup on the pod

The repository is public, so no token goes on a pod. On both pods, work on the container disk, not the volume:

```bash
cd /root
git clone https://github.com/HartsyAI/HartsyInference.git && cd HartsyInference
git checkout <branch under test>                # record git rev-parse HEAD
```

The fetch pod needs nothing else (bash, git, curl, sha256sum). The GPU pod also needs:

```bash
curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 10.0 --install-dir /root/.dotnet
export PATH=/root/.dotnet:$PATH DOTNET_ROOT=/root/.dotnet
python3 -m pip install numpy "huggingface_hub[cli]"
command -v cmake nvcc                           # apt-get install -y cmake if cmake is missing
```

## 4. The run

On the fetch pod, once:

```bash
QWEN4_MODELS_DIR=/workspace/Models QWEN4_RESULTS_DIR=/workspace/qwen4-results QWEN4_DEADLINE_MIN=90 \
    scripts/qwen4_pod_run.sh unattended fetch    # add QWEN4_FETCH_Q8=1 for the q8 arm
```

On the GPU pod, after the fetch pod has finished:

```bash
export QWEN4_MODELS_SOURCE=/workspace/Models QWEN4_RESULTS_DIR=/workspace/qwen4-results
scripts/qwen4_pod_run.sh all                    # preflight .. api, then collect; about 3 to 4 hours
QWEN4_HF=bf16 scripts/qwen4_pod_run.sh hf-reference
scripts/qwen4_pod_run.sh q8
scripts/qwen4_pod_run.sh collect                # again, to fold the optional arms into summary.txt
```

or, as the pod's start command, `QWEN4_STATUS_PORT=8000 scripts/qwen4_pod_run.sh unattended` (section 8).

Every stage can be run alone, in this order (later stages read earlier records from the run folder, `~/qwen4-work/qwen4-run` by
default). In `all` each stage is killed, with everything it started, after `QWEN4_STAGE_TIMEOUT_MIN` (120) minutes:

| Stage | What it does | Main records |
|---|---|---|
| `fetch` (fetch pod, not in `all`) | The Q4_K_M files at the pinned GGUF revision, by curl straight to their final names in the models root, then sha256 | stdout |
| `preflight` | Tools, .NET 10, numpy, driver, GPUs and topology, CPU, RAM, disk, the placement the cards should get; no other GPU process | `environment.txt` |
| `localize` | With `QWEN4_MODELS_SOURCE`: copies the model from the volume to the models root on the container disk (sizes checked) | stdout |
| `build` | Release `net10.0` build of the CLI, the API, Engine.Tests and LLM.Tests | `build/*.log` |
| `download` | `pull qwen4exp` through the CLI into the models root (sha256 checked by the downloader), then `verify`; after `localize` the files are present and only `verify` runs | `download.log` |
| `verify` | Size and sha256 of the three shards and the mmproj against the pins; each pin must be in `ModelCatalog.cs` | stdout |
| `ptx-check` | `check_ptx_isa.sh` | `ptx/check.log` |
| `gpu-lane` | The tiny-model Qwen4 tests of LLM.Tests and Engine.Tests (TRX parsed for CUDA skips) | `gpu-lane/*.trx`, `*.summary` |
| `llama` | Builds llama.cpp at `QWEN4_LLAMA_REF` (commit recorded); on GPU 0 when the model fits it, else on every GPU: greedy top-20 references for the four prompts, a teacher-forced rescoring of one of them (the reference's own floor), the tokenizer ids; `llama-bench` pp512/tg128 | `llama/llama_q4_*.json`, `llama_bench_q4.md` |
| `probe` | Per prompt: the engine teacher-forced on llama.cpp's continuation, cached and recompute, every logit kept; the engine's own greedy run; one TF32-off run | `probe/engine_*.json`, `*.f32`, `peak.txt` |
| `compare` | The gates of section 5 | `compare/results.tsv` |
| `tokenizer` | The engine's tokenizer against llama.cpp's ids | `tokenizer/tokenizer.json` |
| `chat` | The chat fact with the default placement | `chat/chat.txt` |
| `split` | Probe (prose, chat) and the chat fact on `cuda:0` with placement `split`, so the planner chooses the split and records it; one probe (prose) on the composite key `cuda:0+cuda:1`, which loads the split without the planner and is checked by its stages | `split/` |
| `offload` | A PyTorch process holds all but `QWEN4_BALLAST_FREE_MIB` (20,480) of GPU 0; probe with placement `offload`; the chat fact with the default placement and `CUDA_VISIBLE_DEVICES=0`; then all but `QWEN4_BALLAST_SPLIT_FREE_MIB` (12,288) of each GPU, less than the model across both, for split + offload on `cuda:0+cuda:1` | `offload/`, offload statistics in the probe JSON |
| `cli` | The CLI cases of section 1 | `cli/results.tsv`, one log per case |
| `api` | Starts the API on port 5077, runs `qwen4_api_check.py`, then `/admin/memory/free` | `api/api.json`, `server.log` |
| `speed` (optional; one GPU) | Three commits (`QWEN4_SPEED_A/B/C`) on one prompt, 160 cached greedy steps each: B and C teacher-forced on A and compared with it; stage tables for C and A (`QWEN4_PROFILE_FROM=96`); `llama-bench` on the same card (`--n-cpu-moe`, since the model is larger than 24 GB). Each commit is its own worktree. `QWEN4_LINGER_MIN` keeps a finished pod up that long so the status port can be read | `speed/summary.txt`, `speed/*.json`, `speed/results.tsv` |
| `hf-reference` | Pinned transformers (`c7dbc44b`) in a virtual environment; the release at a pinned revision; teacher-forced on llama.cpp's contexts | `hf-bf16/` |
| `q8` | Q8_0 shards at the pinned GGUF revision; llama.cpp references and engine probes on them | `q8/` |
| `collect` | `summary.txt` and `qwen4-run.tar.gz` (logits files left out) | |

Pins: GGUF `ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, BF16 `Qwen/Qwen4-35B-A3B` @
`e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, FP8 `Qwen/Qwen4-35B-A3B-FP8` @ `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c`; sizes and
hashes are in the script. llama.cpp is not pinned in advance (`master` at run time, commit recorded): it must be a build that loads
`qwen4exp`.

**Long API sessions on Linux.** Run the server with `MALLOC_ARENA_MAX=2` and `MALLOC_TRIM_THRESHOLD_=131072`. The host resident set of a long Qwen4 session grows because glibc keeps freed memory in per-thread arenas (about 64 MB anonymous mappings), not because anything leaks: the managed heap stays flat. In a 3-hour soak (898 requests) the resident set grew +97 MiB/h with the defaults and +25 MiB/h with these two variables.

## 5. Gates, fixed before the run

Every comparison is at identical contexts: the engine and the Hugging Face run are teacher-forced on llama.cpp's greedy continuation.
"KL" is the mean over the 32 steps, in nats. Near-ties (the reference's top-1 margin under 0.1 nats) are not counted as flips.
"Top-20 KL" is used where only the candidate writes a logits file (llama.cpp writes none): the KL over the reference's top 20 tokens
plus one bucket for the rest of the vocabulary. It is never negative, so steps cannot cancel in the mean, and it never exceeds the
full KL, so it is a lower bound on it.

| Comparison | Gate | Why this bound |
|---|---|---|
| Engine against llama.cpp, Q4_K_M, each prompt | Top-1 agreement ≥ 0.95; top-20 KL over llama.cpp's top 20 ≤ 0.02 | Same weights, same quantization; only kernels and accumulation order differ. A wrong layer, rope or router moves KL by more than 0.1. |
| Cached decode against recompute, each prompt | Full-vocabulary KL ≤ 0.01 | The same arithmetic in a different order; a state bug shows as a large KL that grows with the step. |
| Split against the baseline | Full KL ≤ 0.01 | Same kernels on two devices. |
| Offload against resident (one GPU, and split + offload) | Full KL ≤ 0.02 | Experts run from the cache or on the host runner; more room for the host path. |
| Engine against the HF release (optional) | Engine's top-20 KL ≤ 1.5 × llama.cpp's + 0.01 | Both GGUF runtimes carry the Q4_K_M error; the engine may not be much further from the original than llama.cpp is. |
| Engine Q8_0 against llama.cpp Q8_0 (optional) | As for Q4_K_M | |
| Tokenizer | 21 of 21 cases equal | |
| Chat, CLI, API | Every listed check passes | |
| GPU lane | No failure, no CUDA skip | |

Reported, not gated: TF32 off against on (expected a small KL; a large one says where the 3060/4090 difference comes from); the
step at which the engine's own greedy run first leaves llama.cpp's; llama.cpp's batched-against-single-token floor; speeds against
`llama-bench`; peak VRAM per stage; whether seeded sampling repeats; the reasoning text.

## 6. Reading a failure

- **Engine against llama.cpp fails, but cached equals recompute and split equals single.** A numerics or kernel difference, or a
  layer bug that all placements share. Run `hf-reference` and `q8`: the side closer to the HF release is the right one. Then a
  per-layer residual comparison (not built yet) finds the first layer that departs.
- **Cached differs from recompute.** A carried-state bug (attention K/V rows, indexer keys, PLE values, or the Gated DeltaNet conv or
  recurrent state); the step where KL jumps says after how many tokens it starts.
- **Offload differs from resident.** The expert cache or the host runner; the probe JSON's `offload` rows show what was resident,
  streamed and on the host.
- **The tokenizer differs.** The probe and compare results still stand (they use llama.cpp's ids); the chat, CLI and API results do
  not until it is fixed.
- **llama.cpp does not load `qwen4exp`.** Use a newer build (`QWEN4_LLAMA_REF`); without a reference the run validates nothing.

## 7. After the run

Copy the run folder (without the logits files) to `benchmarks/results/<date>_qwen4_pod_<gpu>/`, and update the Qwen4 rows of
[MODEL_STATUS_LLM.md](MODEL_STATUS_LLM.md) and the step-8 section of [PARITY_VERIFICATION.md](PARITY_VERIFICATION.md) with the
measured numbers, the commit, the llama.cpp commit and the card. The catalog entry stays `ValidationPending` until every gate
holds; the change of status is a separate decision.

## 8. Driving the pods from an agent session

- **Runpod API key:** saved through the session's credential form for the Runpod API host, never pasted into chat or a log. The
  pods themselves need no key: every Runpod pod comes with `runpodctl` and a pod-scoped key, which `unattended` uses to delete its
  own pod.
- **Start command:** clone and set up as in section 3, then `scripts/qwen4_pod_run.sh unattended [stages]`. It runs the stages,
  copies `summary.txt`, `stages.tsv`, `status.txt` and the tarball to `QWEN4_RESULTS_DIR/<run id>` on the volume, then deletes the
  pod. After `QWEN4_DEADLINE_MIN` (360) it does the same whatever is still running. It never returns on a pod: Runpod restarts a
  container whose command exits, which would run everything again, so it keeps retrying the delete instead.
- **Watching:** with `QWEN4_STATUS_PORT=8000` and port 8000 exposed over HTTP, the run folder is served read-only at the pod's proxy
  address (`https://<pod id>-8000.proxy.runpod.net/`). `status.txt` has a line per stage start and result and ends with `finished`;
  `stages.tsv` has each stage's result and time. Anyone with the address can read it; it holds logs and no secrets.
- **The outside check:** every 10 minutes while a pod exists, the agent reads the pod's state through the API and `status.txt`, and
  terminates the pod itself when the run has finished, when the pod has exited or keeps restarting, when no new status line has come
  for longer than the stage limit, or at the deadline. This does not depend on the pod deleting itself.
- **Stop:** results are on the volume before the pod goes. Delete the volume's model files when the run is in the repository.
