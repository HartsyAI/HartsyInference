# Maxwell-V1-Flash real-weight comparison

Compare the engine's FP8 continuation with the release BF16 forward. This protocol sets proposed thresholds. Measure the FP8 noise floor before interpreting a failure.

## Inputs

- Reference [35 BF16 shards and support files](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/maxwell-reference/REAL_REFERENCE.md#L6-L24) from `maxwell-model/Maxwell-V1-Flash` at `5dd7c6f62165342b5ffc5f0c5b38c2198e82c751` (Apache-2.0, 73,625,607,468 shard bytes).
- Engine `maxwell-model/Maxwell-V1-Flash-FP8` at `6f91969de0d39c9fdbb98306e8826ba4f661125b`. `model.safetensors` is 38,588,885,068 bytes with SHA-256 `3b8b158c1a0656bda3642904a0c5040da7d901fec6167ebff26bf41d69c741ff`.

Get approval before downloading weights. Use only the reviewed local checkpoint (`trust_remote_code=True`). Budget an 80 GB GPU or ≥150 GB host RAM for offload. Adjust `--max-memory` to actual capacity. Proposed Python 3.10/3.11 environment follows. Record torch, transformers and CUDA versions with the run.

- Base: `nvidia/cuda:12.4.1-runtime-ubuntu22.04` with Python 3.10 or 3.11.
- `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124`
- `pip install transformers==4.46.3 accelerate==1.1.1 safetensors numpy`

## Run

Create `/runs/engine` and use a prompt without trailing newlines or thinking overrides. `dump_real.py` uses explicit positions, greedy decode and F32 head logits. If a stop ID occurs, choose a prompt that yields 40 tokens.

## Invocation

```bash
# 1. Reference: BF16 greedy, 40 tokens, raw logits per step
python -I tools/maxwell-reference/dump_real.py --ckpt /models/maxwell-bf16 --prompt-file /runs/prompt.txt \
    --new-tokens 40 --out /runs/maxwell-ref --max-memory "0:70GiB,cpu:200GiB"

# 2. Engine greedy run (FP8, 4090 or equivalent): same prompt text, same 40 tokens
hartsy text "$(cat /runs/prompt.txt)" -m maxwell-v1-flash -b cuda --device cuda:0 --max-tokens 40 --temperature 0 \
    --scores-out /runs/engine/greedy.tsv --set paths.modelsRoot="/models" --set paths.sideModelAutofetch=false -q

# 3. Engine teacher-forced run: the engine scores the reference tokens, from /runs/maxwell-ref/reference.tsv
hartsy text "$(cat /runs/prompt.txt)" -m maxwell-v1-flash -b cuda --device cuda:0 --max-tokens 40 --temperature 0 \
    --teacher-force /runs/maxwell-ref/reference.tsv --scores-out /runs/engine/forced.tsv \
    --set paths.modelsRoot="/models" --set paths.sideModelAutofetch=false -q

# 4. Compare
python -I tools/maxwell-reference/compare_real.py --ref /runs/maxwell-ref/reference.tsv \
    --engine-greedy /runs/engine/greedy.tsv --engine-forced /runs/engine/forced.tsv --tol-logprob 0.10
```

## Interpret

Check the length of `prompt_ids.json` against the engine log. Equal counts cannot prove identical prompt IDs. Require all 40 greedy IDs and teacher-forced argmaxes to match, with absolute logprob error ≤0.10 nat per reference token. Inspect the first failing position's top-two margin before changing tolerances.

Test sparse indexing separately with prompts over 4,096 tokens. This comparison provides no per-layer cosine.
