# Qwen4 long-session soak

[long_session.py](long_session.py) tests Qwen4-35B-A3B via `/v1/chat/completions`. It streams a growing coding session with tools, usage and `reasoning_content`. Check quality after compaction, cache reuse, speed and process memory.

**Run on a disposable Linux host without credentials.** The harness executes generated Python. It tries `unshare -rn`, then falls back to proxy variables if unavailable. Those variables cannot isolate the process.

## Test the harness

```bash
python3 tools/qwen4-soak/selftest.py --out /tmp/soak-selftest
```

This stdlib test checks [task seeds, hidden tests and solutions](tasks/), injected faults, resource guards and stop/resume. `--skip-faults` shortens it. Inspect `selftest.md` and `selftest.json`. Mock speeds, tokens and memory are synthetic.

## Prepare the API

Use the checkout under test, a local GGUF and a fresh scratch directory. Set `GGUF` to the absolute model path. Adjust the models root below. The API reads settings from its home directory.

```bash
W=$(mktemp -d)
mkdir -p "$W/home/.config/hartsyinference"
cat > "$W/home/.config/hartsyinference/settings.json" <<'EOF'
{ "settings": { "paths.modelsRoot": "/mnt/model-storage/Models", "paths.allowDownloads": false, "vram.textContextTokens": 32768 } }
EOF
git rev-parse HEAD > "$W/sha.txt"
dotnet build src/HartsyInference.API -c Release -f net10.0
```

For the 4090 + 3060 test check both GPU identities and availability before launch. Match UUIDs to hardware. Ordinals can vary. Start only with approval and both GPUs free.

```bash
BASE=http://127.0.0.1:5077
nvidia-smi -L
if nvidia-smi && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  HOME="$W/home" XDG_CONFIG_HOME="$W/home/.config" CUDA_DEVICE_ORDER=PCI_BUS_ID HartsyInference__Backend=cuda \
    dotnet src/HartsyInference.API/bin/Release/net10.0/HartsyInference.API.dll --urls "$BASE" > "$W/server.log" 2>&1 &
  SERVER_PID=$!
fi
```

Check `$SERVER_PID` belongs to that API. Wait for `/health` and verify `/settings/engine/vram.textContextTokens` is 32768 and `/settings/engine/paths.allowDownloads` is false. An unavailable reservation endpoint only warns. A known insufficient reservation aborts the run.

## Dry run and soak

```bash
SOAK=tools/qwen4-soak/long_session.py
ARGS=(--base-url "$BASE" --model "$GGUF" --context-limit 32768 --server-pid "$SERVER_PID")
python3 "$SOAK" "${ARGS[@]}" --tasks t01_slugify,t02_stock_bug --no-control --compact-every 8 --max-turns 30 --out "$W/dry"
grep -E 'Placement for|attention caches reserved|Loaded GGUF Qwen4' "$W/server.log"
```

Require a two-card split, the 32,768-token reservation and valid sampler readings. The first answer needs `usage`, `timings` and `usage.prompt_tokens_details.cached_tokens`. Check `dry/report.md` for compaction without fallback, successful recall and no HTTP errors. The dry run lacks control and memory data, so INCOMPLETE is expected.

```bash
RUN="$W/run"
python3 "$SOAK" "${ARGS[@]}" --max-hours 3 --out "$RUN"
```

The last four tasks run first in fresh conversations. The main session cycles through 12 tasks in fresh workspaces, keeping the conversation across tasks. A task reaching 40 requests or two compactions is graded as it stands. [Task list and scoring details](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/qwen4-soak/README.md#L121-L156).

Leave thinking mode fixed to preserve cached prefixes. The default 32,768-token context triggers compaction at 15,584, reserving room for an 8,192-token task reply, probes and summary. Task replies cap at 12,288. Check the printed trigger if budgets change. See [compaction and truncation handling](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/qwen4-soak/README.md#L23-L120).

## Verdicts

Defaults can be overridden with `--t-*`. Record any changes. NO DATA makes a run INCOMPLETE unless another check fails.

| Check | Default pass rule and rationale |
|---|---|
| Quality | Post-compaction control-task passes scaled to four ≥ fresh score − 1. One task allows sampling noise. Report absolute pass rate too. |
| Recall and compaction | At least two compactions. Every scored ticket, decision and needle probe correct. Budget-truncated probes are excluded. |
| Decode | Median tokens/s in the last quarter ≥85% of the first. Only count replies ≥16 tokens to reduce timing noise. |
| Cache | ≥95% of follow-ups reuse ≥90% of the **previous** prompt. Exclude first turns and thinking-mode changes. Newly appended tokens cannot be reused. |
| Prompt latency | p95 `prompt_ms` under 3,000 on cache hits. Exclude zero (untimed) values. |
| Tools | Malformed arguments plus suspected dropped calls ≤ max(1, 1% of calls). Inspect Debug logs for `Malformed model output`. |
| Integrity | Zero loops, garbage or unclosed thinking. Count cut-off tool calls separately. At most 1% of task turns may truncate. |
| Transport | Zero HTTP errors, refusals, stream errors and timeouts. Request limit 1,800 s, also used for first-load stalls. Later stalls time out at 900 s. Ten consecutive unanswered requests stop the run. |
| VRAM | Each card's peak grows by <80 MiB **and** <3%. Allows one observed 64 MiB allocation step. |
| Server RAM | `RssAnon` peak grows by <100 MiB. `VmRSS` includes mapped GGUF pages. |

Memory compares peak values in the last third against the middle third after warm-up. Require ≥1.5 hours and ≥30 readings per third. Slow leaks can resemble allocation steps. Oscillations longer than a third need a longer run. [Threshold rationale and S3 observations](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/qwen4-soak/README.md#L160-L179).

## Stop, resume or rescore

`touch "$RUN/STOP"` stops before the next request. Ctrl+C interrupts sooner. Keep `state.json`, `config.json`, `workspace/`, `events.jsonl` and `samples.jsonl` together.

- Remove your STOP marker and run `python3 "$SOAK" --out "$RUN" --resume`. Supply the new `--server-pid` if the API restarted.
- `python3 "$SOAK" --out "$RUN" --report-only` rebuilds `summary.json` and `report.md`. Use `python3 "$SOAK" --rescore "$RUN/events.jsonl"` to write separate `summary-rescored.json` and `report-rescored.md`.
- Exit codes are 0 pass, 1 failed/incomplete, 2 preflight or wire refusal, 3 stopped, 4 consecutive errors. A stopped session remains partial until resumed.
- Stop only the API process you launched after checking its PID. Confirm GPU memory was released. Keep run artifacts outside the repo.
