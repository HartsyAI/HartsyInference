# Qwen4 long-session soak

An end-to-end soak of Qwen4-35B-A3B served by the HartsyInference API: one long agentic coding session, longer than a normal one,
that checks the engine keeps working and that speed and quality hold up as the context grows, compacts and grows again. It talks
to `/v1/chat/completions` the way a coding harness does: the whole conversation each turn, tools offered, streamed with
`stream_options.include_usage`, reasoning echoed back as `reasoning_content`.

Stdlib Python 3.8+ only. No GPU, no model and no installs are needed to test the harness itself (`selftest.py` uses the mock).

| File | What it is |
|---|---|
| `long_session.py` | The soak: agent loop, tools, task grading, compaction, probes, metrics, sampler, verdicts, report |
| `tasks/` | The graded task suite: per task `task.json`, `seed/` (the project the model starts from), `hidden/` (tests run after the model says it is done), `solution/` (the reference solution) |
| `mock_server.py` | A scripted OpenAI-compatible server that solves the tasks with their reference solutions and can inject faults |
| `selftest.py` | Proves every task is solvable, every detector works, a run survives a stop and resume, and every verdict can fail |

## The session

1. **Control arm.** The last four coding tasks (t09 to t12) run first, each in a fresh conversation: the quality baseline.
2. **Main arm.** One conversation: the twelve coding tasks are appended as user turns one after another. Tool results, file contents
   and the model's own reasoning make the context grow. Each round uses fresh project folders (`r1-t01_slugify/`, `r2-...`), and
   rounds repeat until `--max-hours` (default 3) or `--max-turns`.
3. **Compaction.** Before a request whose projected prompt (the last `prompt_tokens` + `completion_tokens` from the usage frame, plus
   an estimate of what was appended since, at 3 characters per token) passes `min(0.9 x --context-limit, --context-limit - --max-tokens)`,
   the harness does what real clients do: it asks the model for a concise state summary, starts a fresh conversation with only the
   system prompt, that summary and the next task (or "continue the task in progress"), and goes on. With 32,768 tokens and
   `--max-tokens 4096` that is 28,672 tokens (87.5%). Every request is sized so prompt + `max_tokens` stays inside the reservation
   (the engine refuses a request that outgrows its caches when there is no room): task turns always fit because they compact first;
   a compaction or probe request at a full context gets a smaller `max_tokens` (at least 1,024), and when even that does not fit,
   the newest tool output (not yet sent) is replaced by a stub. The report counts both. A 3-hour run crosses many compactions;
   fewer than two fails the run.
4. **Probes.** The ticket probe asks for the ticket ID of the oldest task in the conversation once it holds three tasks; the decision
   probe asks what the model decided in the ambiguous-spec task, one task later. Before each compaction, where the context is
   fullest, the conversation is asked whatever it has not been asked yet plus the **needle**: the sprint codename given in its first
   message. The needle is asked once more at the end of the session.
5. **Checkpoint.** Every request, task result, probe and compaction is appended to `events.jsonl` (fsynced) and the run state to
   `state.json`. `--resume` continues from the last checkpoint; records written after it are dropped and redone. The workspace
   keeps whatever files the interrupted turn had already written.

The tools the harness executes itself: `list_dir`, `read_file` (400-line slices), `write_file`, `edit_file` (exact replacement, one
occurrence), `run_tests` (`python -m unittest discover -s tests` in the project, 120 s timeout) and `run_python` (30 s timeout). They
are confined to `<out>/workspace/`. Subprocesses run under `unshare -rn` (no network namespace) when the Linux host allows it,
otherwise with proxy variables that point nowhere (best effort). `edit_file` is beyond the four tools first listed for this
harness: without it the 600-line task needs a whole-file rewrite of about 7,000 tokens, more than `max_tokens`, which real coding
harnesses avoid the same way.

A tool call whose arguments are not a JSON object is counted, does not run, and goes back into the history with arguments `{}`
(its tool result quotes what was sent): the Qwen4 encoder refuses a history with non-JSON arguments
(`Qwen4ChatEncoder`, "has arguments that are not valid JSON"), so echoing it verbatim would wedge the conversation.

The first answered request must carry `usage`, `timings` and `usage.prompt_tokens_details.cached_tokens`, or the run aborts (exit
2); before anything starts, one sampler reading must show the GPUs (and the server's `VmRSS` when `--server-pid` is given).

Sampling is left to the engine defaults (no sampling fields are sent), and thinking is the engine default (on for Qwen4).

## The tasks

| # | Task | Ticket | Graded by |
|---|---|---|---|
| t01 | Implement `slugify` from its docstring | SLUG-4417 | 7 hidden tests |
| t02 | Fix two bugs that failing tests show | INV-2093 | 5 hidden tests |
| t03 | Fix a crash from a stack trace (legacy `value` column, empty amounts) | RPT-5520 | 5 hidden tests |
| t04 | Refactor duplicated pricing code, tests staying green | BIL-3308 | 3 hidden tests incl. a source check that the copies are gone |
| t05 | Add priorities across two files (store and CLI) | TODO-8812 | 5 hidden tests |
| t06 | Parse a small recipe file format with line-numbered errors | RCP-1186 | 4 hidden tests (12 error cases) |
| t07 | Implement an interval set with its edge cases | DS-6024 | 8 hidden tests incl. 600 random operations against a Python set |
| t08 | Write tests for a tax module | TAX-7350 | Mutation: the tests must pass on the original and kill at least 5 of 7 mutants |
| t09 | Split a bill under an ambiguous spec: choose, document in `DECISIONS.md`, say what you would have asked | PAY-9061 | 5 hidden tests that follow the recorded choice (either choice can pass) |
| t10 | Multi-step change: rename across 4 modules and the README, new module, negative amounts (6+ tool calls) | SHOP-4721 | 6 hidden tests |
| t11 | Change one function in a 601-line legacy module without breaking the others | LED-2264 | 9 hidden tests over every function in the module |
| t12 | Parse timestamps, UTC offsets, epoch and relative times | TIME-3175 | 5 hidden tests (18 rejected inputs) |
| r01 | Recall probe: ticket ID of the oldest task in the conversation | | Exact ID, no other ID in the answer |
| r02 | Recall probe: the leftover-cents decision of t09 | | The word matches `DECISIONS.md` |

`selftest.py` checks that each seed fails its grading and each reference solution passes it (t09 has two, one per choice).

## Metrics

Per request (`events.jsonl`, kind `request`): conversation and turn index, purpose (task, compaction, probe, needle), `prompt_tokens`,
`cached_tokens` and their ratio, `completion_tokens`, time to first token (`timings.prompt_ms`) and wall-clock first token,
prompt tokens/s, decode tokens/s from `timings.predicted_per_second` and from the wall clock as a cross-check, finish reason, tool
calls and tool-call JSON failures, wall time, HTTP status, error, timeout, and the integrity flags. The field names are the ones
`src/HartsyInference.API/OpenAiDtos.cs` (`ChatUsage`, `ChatTimings`) and `Endpoints/ChatStreamTranslator.cs` write.

Every `--sample-interval` seconds (10) a background thread appends to `samples.jsonl`: `nvidia-smi` memory and utilization per GPU,
the server's `VmRSS` and `RssAnon` from `/proc/<--server-pid>/status`, and `free -m`.

Integrity flags per reply: `repetition_loop` (the text ends in a block repeated 4+ times, or one 8-word sequence covers 30% of a
long text), `token_run` (one character 200+ times or one word 40+ times in a row), `garbled` (invalid UTF-8 or U+FFFD),
`control_chars`, `empty_reply` (no content and no tool call), `thinking_unclosed` (reasoning cut by the token limit with no
answer), `think_tag_in_content`.

## Verdicts

Fixed before any result; each is a `--t-*` option. A verdict without data is NO DATA, which fails the run.

| Verdict | Passes when | Default and why |
|---|---|---|
| `quality_vs_control` | Main-arm attempts at the four control tasks after the first compaction, scaled to 4, pass at least control - 1 | One task of slack: sampling noise on four tasks; two lost tasks is a real drop. The absolute main-arm pass rate is reported beside it |
| `decode_speed_stability` | Median decode tok/s of the last quarter of main-arm requests >= 0.85 x the first quarter | Requests of 16+ completion tokens only. Attention over a longer context costs a little; 15% is the most the box's expected 55-110 tok/s range should lose to context |
| `cache_reuse` | At most 5% of follow-up turns reuse less than 0.9 of the previous prompt | The first request of each conversation (start, after a compaction, control) is excluded. Gated on `cached_tokens / previous prompt_tokens`, because that prompt is a prefix of the next one and the engine's retained conversation should supply all of it; `cached_tokens / prompt_tokens` is reported too but cannot gate, since a turn that appends a 3k-token file to a 6k-token conversation is at most 67% cached with perfect reuse |
| `ttft_cache_hits` | 95th percentile of `timings.prompt_ms` on turns that reused 0.9+ is under 3,000 ms | The expected follow-up range is 0.1-5 s; a cache hit prefills only the new tokens, so 3 s holds for a few thousand new tokens. p95 so one stray turn does not decide it |
| `tool_call_json` | Malformed tool-call arguments <= max(1, 1% of calls) | A harness retries a bad call at the cost of a turn; a parser or grammar regression gives many |
| `output_integrity` | No reply flagged | Any loop, garbage or unclosed thinking is a defect |
| `http_errors` | No HTTP error, pre-stream refusal or mid-stream error frame | |
| `timeouts` | None (no byte for `--stall-timeout` 300 s, or a request over `--request-timeout` 1,800 s) | |
| `vram_flat` | Every GPU within +-3% of its reading after the first answered turn | Context is reserved at load (`vram.textContextTokens`), so memory should not move |
| `rss_growth` | Server `VmRSS` grows less than 1,024 MiB over the session | Needs `--server-pid` |
| `recall` | Every probe and the needle answered correctly | |
| `compactions` | 2 or more | The soak must cross compactions to test them |

The run writes `summary.json` (machine-readable: verdicts, totals, quarters, per task, per conversation, probes, compactions) and
`report.md`, and prints the verdict table. Exit code: 0 all pass, 1 a verdict failed or had no data, 2 the wire check failed,
3 stopped (resume it). A flagged reply's record keeps both ends of its content and the tail of its reasoning, so a false positive
can be judged.
`--report-only` recomputes both from the records.

## Self-test (no model)

```bash
python3 tools/qwen4-soak/selftest.py --out /tmp/soak-selftest
```

It checks the tasks (each seed fails, each reference passes, the mutation suite kills 7 of 7), the detectors on known text, then a
clean run against the mock that a STOP file interrupts part-way (mid-task) and `--resume` finishes: every verdict must pass, the
event log must hold each record once, and the ticket, decision and needle probes must run. Then one run per verdict with a fault
aimed at it; that verdict must fail. It takes a few minutes. Results: `selftest.md` and `selftest.json` in `--out`.

## Box runbook (RTX 4090 + RTX 3060, Linux)

The model does not fit the two cards, so it should load split over `cuda:0` and `cuda:1` with the rest of the experts offloaded to
host memory. Under `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `cuda:0` must be the 4090 and `cuda:1` the 3060.

The API cannot be handed the composite key `cuda:0+cuda:1`: `/v1/chat/completions` sets no per-request device, and the server's
`HartsyInference__Backend` is one selector (`TextService.PrimaryDeviceKey` takes its kind and ordinal). So the server starts with
`HartsyInference__Backend=cuda` and the placement planner chooses the split when both cards are free. That is checked in the log
after the dry run below (an earlier API run on two 24 GB cards logged
`Placement for '...gguf': Split on cuda+cuda:1`); a placement of `Offload` on `cuda` alone means the 3060 was not used: stop.

**Before you start.** The GPUs must be free (the gate below), and the GPU session's own rules apply (a both-card run needs the
owner's "GPU free" in that chat). Everything goes under `/mnt/model-storage/scratch`; nothing on the root volume outside the repo.

```bash
export REPO=<the box's HartsyInference checkout> SHA=<commit under test> CUDA_DEVICE_ORDER=PCI_BUS_ID
export W=/mnt/model-storage/scratch/qwen4-soak-$(date +%Y%m%d-%H%M) WT=$REPO/.claude/worktrees/qwen4-soak-run
export GGUF=/mnt/model-storage/Models/llm/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf PORT=5077
mkdir -p $W/home/.config/hartsyinference $W/logs
cd $REPO && git fetch origin && git worktree add $WT $SHA && cd $WT && git rev-parse HEAD | tee $W/logs/sha.txt
timeout 1500 dotnet build src/HartsyInference.API/HartsyInference.API.csproj -c Release -f net10.0 > $W/logs/build.log 2>&1; tail -3 $W/logs/build.log
```

The API reads its knobs from `~/.config/hartsyinference/settings.json`, not from `--set`, so give it a scratch HOME whose settings
reserve the context (raise `vram.textContextTokens` and pass the same number as `--context-limit`):

```bash
cat > $W/home/.config/hartsyinference/settings.json <<'EOF'
{ "settings": { "paths.modelsRoot": "/mnt/model-storage/Models", "paths.allowDownloads": false, "vram.textContextTokens": 32768 } }
EOF
```

Start the server, only if the GPUs are free (one command, so the check cannot go stale):

```bash
df -h / /mnt/model-storage && nvidia-smi -L \
 && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] \
 && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=1500{b=1} END{print b+0}')" = 0 ] \
 && echo "GPU free" \
 && (HOME=$W/home HartsyInference__Backend=cuda setsid dotnet $WT/src/HartsyInference.API/bin/Release/net10.0/HartsyInference.API.dll \
       --urls http://127.0.0.1:$PORT > $W/logs/server.log 2>&1 < /dev/null & echo $! > $W/logs/server.pid) \
 || echo "GPU busy: not launched"
for i in $(seq 1 90); do curl -sf http://127.0.0.1:$PORT/health > /dev/null && break; sleep 2; done; echo "health after $i tries"
curl -s http://127.0.0.1:$PORT/settings/engine/vram.textContextTokens; echo     # must show 32768
curl -s http://127.0.0.1:$PORT/settings/engine/paths.allowDownloads; echo       # must show false
```

`server.pid` holds the id of the `dotnet` process itself (`setsid` execs it), which is what `--server-pid` needs. Check it with
`ps -o pid,cmd -p $(cat $W/logs/server.pid)`.

**Dry run first** (about 10 to 20 minutes, the model loads on its first request): two tasks, no control arm, 15 requests. It
proves the wire format (the harness aborts with exit 2 if `usage`, `timings` or `cached_tokens` is missing), the sampler and the
placement before three hours are spent:

```bash
cd $WT && timeout 3600 python3 tools/qwen4-soak/long_session.py --base-url http://127.0.0.1:$PORT --model $GGUF \
    --context-limit 32768 --server-pid $(cat $W/logs/server.pid) --tasks t01_slugify,t02_stock_bug --no-control \
    --max-turns 15 --out $W/dry 2>&1 | tee $W/logs/dry.log; echo "dry exit ${PIPESTATUS[0]}"
grep -E "Placement for|attention caches reserved|Loaded GGUF Qwen4|Qwen4 stage" $W/logs/server.log | tail -6
```

Go on only if the dry run did not exit 2, the log shows `Placement for '...': Split on cuda+cuda:1`, and the caches line says
`reserved for 32,768 tokens (set by vram.textContextTokens)`. (The dry run's own verdicts will read NO DATA or FAIL for quality and
compactions; that is expected at 15 requests.)

Run the soak (about 3 hours):

```bash
cd $WT && setsid python3 tools/qwen4-soak/long_session.py --base-url http://127.0.0.1:$PORT --model $GGUF \
    --context-limit 32768 --max-hours 3 --server-pid $(cat $W/logs/server.pid) --out $W/run \
    > $W/logs/soak.log 2>&1 < /dev/null &
tail -f $W/logs/soak.log            # a line per task, probe and compaction; the verdict table at the end
```

Outputs, all in `$W/run`: `events.jsonl`, `samples.jsonl`, `state.json`, `config.json`, `workspace/` (every attempt's project),
`summary.json`, `report.md`; server log and build log in `$W/logs`.

**Stop safely:** `touch $W/run/STOP` stops before the next request (a request in flight finishes first; to stop at once, `kill -INT`
the soak's python process). Both keep the checkpoint; the summary of what ran so far is still written. **Resume:** remove the STOP
file and run `python3 tools/qwen4-soak/long_session.py --out $W/run --resume` (add `--max-hours 4` to extend the budget, and
`--server-pid` again if the server was restarted). **Recompute the report:** `--out $W/run --report-only`.

**Stop the server** by its exact id, never by a command-line pattern (other sessions run the same DLL):
`kill -TERM $(cat $W/logs/server.pid)` (a background process may ignore SIGINT), then after 30 s
`kill -KILL $(cat $W/logs/server.pid) 2>/dev/null`; confirm with `nvidia-smi` that its memory is gone.
Commit nothing from `$W`; the worktree can be removed after the run with the owner's yes.

## Limits

- The harness is validated against the mock only. The wire format (frame and field names) is copied from the API source, not
  observed from the real server: the tiny Qwen4 GGUF test fixture (`tiny_qwen4exp_f32.gguf`) has no `tokenizer.*` metadata or chat
  template, so no real-API serve was attempted. The box dry run is the first contact with the real wire; it aborts if a field is
  missing.
- The mock's token counts are characters / 4; its speeds and memory readings are invented. Only the box run measures anything.
- A task's verdict needs the model to say it is done; a task that hits `--task-max-requests` (40) or two compactions is graded as it
  stands.
