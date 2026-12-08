# Qwen4-35B-A3B: pod run plan and runbook

This is the plan for the first end-to-end run of Qwen4-35B-A3B (`qwen4exp`, the ggml-org Q4_K_M GGUF) on a rented CUDA pod, and
the runbook for it. `scripts/qwen4_pod_run.sh` runs every stage below; each stage writes its logs and records to one run folder,
and `collect` summarizes them. **No pod run has been made yet.** Where the model stands today is in the Qwen4 section of
[MODEL_STATUS_LLM.md](MODEL_STATUS_LLM.md); the open device question it should help settle is the Qwen4 step-8 divergence in
[PARITY_VERIFICATION.md](PARITY_VERIFICATION.md).

## 0. Decisions that are yours, before any spend

- **Approve this plan and the gates in section 5.** They are fixed before the run. A gate changed after a result is seen needs a
  written reason in the results.
- **The pod and the budget** (section 2): two 80 GB GPUs, about 10 GPU-hours with the optional arms. Price it at rental time.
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
| Layer split over two GPUs: placement `split` (the planner) and the composite key `cuda:0+cuda:1` (no planner) | `split` | Gated against the single-GPU logits; the planner records `Split`; both run on two stages; the chat fact on the planned split |
| Expert offload (one GPU, and split + offload) under a VRAM ballast | `offload` | Gated against resident logits; with only GPU 0 visible, the default placement must choose `Offload` by itself (with a free second GPU it rightly prefers a split); the split under ballast must attach expert offloads |
| CLI `text`: catalog id, model path, thinking with low effort, system prompt, seeded sampling twice, a long prompt file, the image refusal, the split | `cli` | Each case passes (table in `cli/results.tsv`) |
| API `/v1/chat/completions`: non-streamed, streamed, thinking, `reasoning_effort`, two requests at once, image refusal, 8k and 32k needle prompts, a 20-request soak, `/admin/memory/free` | `api` | Each check passes (`scripts/qwen4_api_check.py`); soak growth at most 512 MiB; memory free gives back at least 20,000 MiB |
| CUDA kernels on tiny fixtures (parity, cached decode, packed Q8_0, numerics probe, the two-device split) | `gpu-lane` | No failure; no fact skipped for want of CUDA or of a second GPU |
| TF32 off against on | `probe`, `compare` | Reported only |
| Speed: engine prefill and decode against `llama-bench` on the same card | `probe`, `llama`, `api` | Reported only |
| Full-precision reference (optional) | `hf-reference` | Gated: the engine's distance to the release against llama.cpp's |
| Q8_0 quantization (optional) | `q8` | Gated like Q4_K_M |

**Not covered, because it is not built** (each is refused by name today, so the run checks the refusal where it can):

- **Image input on the text route.** The vision tower is parity-checked on a tiny CPU checkpoint only; `TextService` refuses image
  blocks for `qwen4exp`. The `cli` and `api` stages check the refusal (a clear error, not a crash).
- **The Hugging Face safetensors route on the GPU** (`Qwen4MappedWeights` exists; `TextService` does not route it). FP8 and NVFP4
  checkpoints load only on the host reference, which refuses anything over 1 GiB.
- **Vulkan, tool calling, MTP and speculative decoding, LoRA.**
- **Consumer cards.** The step-8 divergence was seen between an RTX 3060 and an RTX 4090; this run gives the reference that
  question lacked, but repeating the 3060/4090 comparison needs those cards (a later, separate run).

## 2. Pod spec

- **GPUs: 2 × H100 80 GB** (SXM or PCIe). Two cards because the split stage needs two and the BF16 reference (114 GB) needs 160 GB.
  The Q4_K_M model itself is about 31 GiB and fits one card; a one-GPU pod runs everything except `split` (recorded as skipped)
  and the BF16 arm. **Fallback: 2 × A100 80 GB** (compute capability 8.0: the FP8 arm needs 8.9 or newer, the BF16 arm is fine).
- **Driver 580 or newer** (CUDA 13): the shipped PTX is ISA 9.0. Pick a host that reports CUDA 13 (RunPod's CUDA-version filter);
  `preflight` refuses an older driver.
- **Image:** a RunPod PyTorch image with a CUDA devel toolkit (nvcc and cmake build llama.cpp; PyTorch runs the ballast and the
  HF arm). .NET 10 is installed on the pod (section 3).
- **Host RAM: 128 GB or more.** The offload stage keeps the streamed experts in host memory; the BF16 load passes through it.
- **Network volume: 300 GB** with both optional arms (Q4_K_M 33 GB, Q8_0 60 GB, BF16 114 GB, the hub cache and a virtual
  environment, llama.cpp, the run folder); 100 GB without them. Same region as the pod.
- **Time.** `all` about 3 hours; `hf-reference` about 40 minutes and `q8` about 30 more. Roughly 4 to 5 hours of pod time, so about
  10 GPU-hours. These are estimates, not measurements; the run records each stage's time in `stages.tsv`.

## 3. Setup on the pod

```bash
cd /workspace                                   # the network volume
git clone https://github.com/HartsyAI/HartsyInference.git && cd HartsyInference
git checkout <branch under test>                # record git rev-parse HEAD
curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 10.0 --install-dir /workspace/dotnet
export PATH=/workspace/dotnet:$PATH DOTNET_ROOT=/workspace/dotnet
export HF_HOME=/workspace/hf-cache              # keep the hub cache on the volume
python3 -m pip install numpy "huggingface_hub[cli]"
command -v cmake nvcc                           # apt-get install -y cmake if cmake is missing
scripts/qwen4_pod_run.sh preflight
```

The repository is private: the clone needs a read-only token on the pod (a fine-grained token with contents read on this
repository, held as a pod secret). Never write it into a command line that is logged.

## 4. The run

```bash
scripts/qwen4_pod_run.sh all                    # preflight .. api, then collect; about 3 hours
QWEN4_HF=bf16 scripts/qwen4_pod_run.sh hf-reference
scripts/qwen4_pod_run.sh q8
scripts/qwen4_pod_run.sh collect                # again, to fold the optional arms into summary.txt
```

Every stage can be run alone, in this order (later stages read earlier records from the run folder, `/workspace/qwen4-run` by
default):

| Stage | What it does | Main records |
|---|---|---|
| `preflight` | Tools, .NET 10, numpy, driver, GPUs and topology, CPU, RAM, disk; no other GPU process | `environment.txt` |
| `build` | Release `net10.0` build of the CLI, the API, Engine.Tests and LLM.Tests | `build/*.log` |
| `download` | `pull qwen4exp` through the CLI into `/workspace/Models` (sha256 checked by the downloader), then `verify` | `download.log` |
| `verify` | Size and sha256 of the three shards and the mmproj against the pins; each pin must be in `ModelCatalog.cs` | stdout |
| `ptx-check` | `check_ptx_isa.sh` | `ptx/check.log` |
| `gpu-lane` | The tiny-model Qwen4 tests of LLM.Tests and Engine.Tests (TRX parsed for CUDA skips) | `gpu-lane/*.trx`, `*.summary` |
| `llama` | Builds llama.cpp at `QWEN4_LLAMA_REF` (commit recorded); on GPU 0: greedy top-20 references for the four prompts, a teacher-forced rescoring of one of them (the reference's own floor), the tokenizer ids; `llama-bench` pp512/tg128 | `llama/llama_q4_*.json`, `llama_bench_q4.md` |
| `probe` | Per prompt: the engine teacher-forced on llama.cpp's continuation, cached and recompute, every logit kept; the engine's own greedy run; one TF32-off run | `probe/engine_*.json`, `*.f32`, `peak.txt` |
| `compare` | The gates of section 5 | `compare/results.tsv` |
| `tokenizer` | The engine's tokenizer against llama.cpp's ids | `tokenizer/tokenizer.json` |
| `chat` | The chat fact on GPU 0 | `chat/chat.txt` |
| `split` | Probe (prose, chat) and the chat fact on `cuda:0` with placement `split`, so the planner chooses the split and records it; one probe (prose) on the composite key `cuda:0+cuda:1`, which loads the split without the planner and is checked by its stages | `split/` |
| `offload` | A PyTorch process holds all but `QWEN4_BALLAST_FREE_MIB` (20,480) of GPU 0; probe with placement `offload`; the chat fact with the default placement and `CUDA_VISIBLE_DEVICES=0`; then all but `QWEN4_BALLAST_SPLIT_FREE_MIB` (12,288) of each GPU, less than the model across both, for split + offload on `cuda:0+cuda:1` | `offload/`, offload statistics in the probe JSON |
| `cli` | The CLI cases of section 1 | `cli/results.tsv`, one log per case |
| `api` | Starts the API on port 5077, runs `qwen4_api_check.py`, then `/admin/memory/free` | `api/api.json`, `server.log` |
| `hf-reference` | Pinned transformers (`c7dbc44b`) in a virtual environment; the release at a pinned revision; teacher-forced on llama.cpp's contexts | `hf-bf16/` |
| `q8` | Q8_0 shards at the pinned GGUF revision; llama.cpp references and engine probes on them | `q8/` |
| `collect` | `summary.txt` and `qwen4-run.tar.gz` (logits files left out) | |

Pins: GGUF `ggml-org/Qwen4-35B-A3B-GGUF` @ `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11`, BF16 `Qwen/Qwen4-35B-A3B` @
`e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, FP8 `Qwen/Qwen4-35B-A3B-FP8` @ `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c`; sizes and
hashes are in the script. llama.cpp is not pinned in advance (`master` at run time, commit recorded): it must be a build that loads
`qwen4exp`.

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
| Split against single GPU | Full KL ≤ 0.01 | Same kernels on two devices. |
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

## 8. Driving the pod from an agent session

- **RunPod API key:** saved through the session's credential form for the RunPod API host, never pasted into chat or a log.
- **Repository on the pod:** the read-only token of section 3, as a pod secret.
- **Start and results:** the pod's start command runs sections 3 and 4 and then serves the run folder read-only on one HTTP port;
  the agent reads `summary.txt` and the records through the pod's HTTPS proxy address. No write access to the repository is given
  to the pod.
- **Stop:** terminate the pod as soon as the results are copied; delete the network volume when they are in the repository.
