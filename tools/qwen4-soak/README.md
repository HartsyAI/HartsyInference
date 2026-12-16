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
3. **Compaction.** The harness projects the next prompt: the last `prompt_tokens` + `completion_tokens` from the usage frame, plus
   an estimate of what was appended since, at 3 characters per token. When that passes the trigger, it does what real clients do:
   it asks the model for a concise state summary, starts a fresh conversation with only the system prompt, that summary and the
   next task (or "continue the task in progress"), and goes on. The trigger leaves room for the end of a conversation:
   `min(0.9 x context, context - min_task_reply - reserve)`. The reserve is the needle and the summary request with their whole
   replies, plus the ticket and decision probes with at least min(1,024, probe budget) each (each with a 200-token question).
   The budgets follow the thinking mode of those requests:
   - Thinking on (the default `--probe-thinking same`): `--probe-max-tokens` 3,072 and `--summary-max-tokens` 3,072, so a
     reasoning reply has room to finish.
   - `--probe-thinking off`: 256 and 2,048, trigger 32,768 - 8,192 - 3,616 = 20,960 (64%).
   - With thinking on (the default): 32,768 - 8,192 - 8,992 = 15,584 (48%). `--compact-at` (0.9) only binds at larger contexts.
   - A configuration whose trigger leaves no room for the system prompt, the tools and one task (or with `--min-task-reply`
     outside 1..`--max-tokens`, or `--spiral-turns` under 1) is refused with exit 2 before anything runs.

   A probe, needle or summary whose budget runs out inside its reasoning (`finish_reason` `length`, no answer) is flagged
   `probe_truncated`. That flag is a harness budget, not a defect: it is reported, it does not fail `output_integrity`, and
   the probe is left out of `recall` instead of being scored wrong.

   The trigger also keeps `--min-task-reply` free for the task turn that crosses it. In every case that turn (prompt + its reply), three probes and the summary end within
   32,768.
   - **Keep the thinking mode fixed within a conversation.** The probes, the needle and the summary use the same thinking mode as
     the task turns (`--probe-thinking same`, the default). The Qwen4 prompt's first line names the reasoning mode
     (`Reasoning effort is set to ...`, `Qwen4ChatEncoder`). So a request that switches thinking on or off inside a conversation
     shares no prefix with the conversation the engine retained, and pays one full re-prefill.

     The first box dry run, which asked the probes with thinking off, measured exactly that: 3 of 28 follow-ups had zero reuse.
     `--probe-thinking off` remains for comparison. Those turns are reported as thinking-mode switches with their time to first
     token, and are left out of `cache_reuse`.
   - Every request is sized so prompt + `max_tokens` stays inside the reservation: past it the engine grows its caches if a stage
     has room, else refuses. Only the tool output of the crossing turn can still overshoot. For that case, a side request gets a
     smaller `max_tokens`, and if that is not enough the newest unsent tool output is replaced by a stub. The report counts both.
   - Before anything runs, the harness reads `/settings/engine/vram.textContextTokens` and refuses (exit 2) a `--context-limit`
     above it.
   - A 3-hour run crosses many compactions; fewer than two fails the run. `--compact-every N` also compacts after N requests of a
     conversation, so the short dry run exercises the compaction path.
4. **Probes.** The ticket probe asks for the ticket ID of the oldest task in the conversation once it holds three tasks. The
   decision probe asks what the model decided in the ambiguous-spec task, one task later. Before each compaction, where the
   context is fullest, the conversation is asked whatever it has not been asked yet, plus the **needle**: the sprint codename
   given in its first message. The needle is asked once more at the end of the session.
5. **Checkpoint.** Every request, task result, probe and compaction is appended to `events.jsonl` (fsynced) and the run state to
   `state.json`. `--resume` continues from the last checkpoint; records written after it are dropped and redone. The workspace
   keeps whatever files the interrupted turn had already written.

The tools the harness executes itself: `list_dir`, `read_file` (400-line slices), `write_file`, `edit_file` (exact replacement, one
occurrence), `run_tests` (`python -m unittest discover -s tests` in the project, 120 s timeout) and `run_python` (30 s timeout). They
The file tools are confined to `<out>/workspace/`. The model's code (`run_tests`, `run_python`, and the grading runs) is bounded:

- **Network:** it runs under `unshare -rn` (no network namespace) when the Linux host allows it; otherwise it gets proxy variables
  that point nowhere, which is best effort only.
- **Home:** a throwaway `HOME`.
- **Limits:** on POSIX, `RLIMIT_AS` 4 GiB, `RLIMIT_CPU` its timeout + 5 s and `RLIMIT_FSIZE` 256 MiB.
- **Wall time:** a timeout that kills its process group.
- **Output:** the first and last 32 KiB are kept, and a process that writes more than 1 MiB is killed.

Beyond that it can read the box user's files: it is trusted the way a coding agent on a dev box is. `edit_file` is beyond the
four tools first listed for this harness: without it the 600-line task needs a whole-file rewrite of about 7,000 tokens, more
than `max_tokens`, which real coding harnesses avoid the same way.

**Tool-call failures.** Two kinds are counted:

- **Malformed arguments.** A call whose arguments are not a JSON object does not run. It goes back into the history with arguments
  `{}`, and its tool result quotes what was sent. Echoing it verbatim would wedge the conversation: the Qwen4 encoder refuses a
  history with non-JSON arguments (`Qwen4ChatEncoder`, "has arguments that are not valid JSON").
- **Suspected dropped calls.** On Qwen4, malformed calls rarely reach the wire: the engine's parser assembles each call whole and
  drops a body it cannot parse, logging it only at Debug ("Malformed model output"). What shows instead is a reply with no call
  but call markup in its content (`<tool_call>`, `<function=...>`, `{"name": "<tool>"...`), or a `tool_calls` finish with no
  call. Those replies are counted under `tool_call_json`, and the model is asked to send the call again (twice at most).

**Checks and stops.**

- The first answered request must carry `usage`, `timings` and `usage.prompt_tokens_details.cached_tokens`, or the run aborts
  (exit 2).
- Before anything starts, one sampler reading must show the GPUs (and the server's `VmRSS` when `--server-pid` is given).
- Until the first answer, the stall limit is `--request-timeout` (1,800 s), because a cold load of the 38.5 GB GGUF sends
  nothing but status frames. After that it is `--stall-timeout` (900 s).
- After `--max-consecutive-errors` (10) requests in a row with no answer, the run stops with its checkpoint (exit 4, verdict
  `server_alive` FAIL), instead of spinning until `--max-hours`.
- A failure the server reports after the headers (`event: error`) is recorded with its message.

Sampling is left to the engine defaults (no sampling fields are sent), and thinking is the engine default (on for Qwen4).

**Task-turn budget and cut tool calls.** A task turn gets up to `--max-tokens` (12,288), but never more than the room the end of
the conversation needs. The compaction trigger keeps `--min-task-reply` (8,192) free, so with 32,768 tokens the trigger is 15,584
tokens (48%). The cost: conversations are shorter than with the old 4,096 budget.

The reason is the S3 run on the box. 20 of its 1,511 replies were task turns that stopped at `max_tokens` = 4,096 with no tool
call, 17 of them in one conversation: the model had closed its reasoning and started a long `write_file` call that ran past the
limit. The engine drops such an unclosed call, and a fix is coming that returns the partial call text as content.

The harness now classifies these replies as `tool_call_truncated`, instead of `empty_reply` or `thinking_unclosed`, when a task
turn has finish `length` and no tool call, and either:

- completion tokens equal `max_tokens` and the content is empty or reasoning-only (today's engine), or
- the content holds an unclosed `<tool_call>` / `<function=` header (after the engine fix).

When that happens, the model is told the call was lost and to resend it in smaller pieces. After `--spiral-turns` (3) such
turns in a row, the task stops as failed (`truncation_spiral`) and the session moves on.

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
answer, on a task turn), `think_tag_in_content`. On a probe, needle or summary the same cut is `probe_truncated`, reported only.

## Verdicts

Fixed before any result; each is a `--t-*` option. A verdict without data is NO DATA, which fails the run.

| Verdict | Passes when | Default and why |
|---|---|---|
| `quality_vs_control` | Main-arm attempts at the four control tasks after the first compaction, scaled to 4, pass at least control - 1 | One task of slack: sampling noise on four tasks; two lost tasks is a real drop. The absolute main-arm pass rate is reported beside it |
| `decode_speed_stability` | Median decode tok/s of the last quarter of main-arm requests >= 0.85 x the first quarter | Requests of 16+ completion tokens only. Attention over a longer context costs a little; 15% is the most the box's expected 55-110 tok/s range should lose to context |
| `cache_reuse` | At most 5% of follow-up turns reuse less than 0.9 of the previous prompt | The first request of each conversation (start, after a compaction, control) is excluded. Gated on `cached_tokens / previous prompt_tokens`, because that prompt is a prefix of the next one and the engine's retained conversation should supply all of it; `cached_tokens / prompt_tokens` is reported too but cannot gate, since a turn that appends a 3k-token file to a 6k-token conversation is at most 67% cached with perfect reuse. A follow-up whose previous request used another thinking mode is a mode switch (a full re-prefill by design), counted and timed apart in the report, not gated |
| `ttft_cache_hits` | 95th percentile of `timings.prompt_ms` on turns that reused 0.9+ is under 3,000 ms | The expected follow-up range is 0.1-5 s; a cache hit prefills only the new tokens, so 3 s holds for a few thousand new tokens. p95 so one stray turn does not decide it. A `prompt_ms` of 0 (untimed) is left out, not counted as fast; the new-token and prefill-rate percentiles are printed beside it so a FAIL can be read |
| `tool_call_json` | Malformed arguments plus suspected dropped calls <= max(1, 1% of calls) | A harness retries a bad call at the cost of a turn; a parser or grammar regression gives many. Dropped calls are counted because on Qwen4 they are the only visible form |
| `output_integrity` | No reply flagged | Any loop, garbage or unclosed thinking is a defect. A task turn classified as `tool_call_truncated` is counted under `budget_truncation` instead |
| `budget_truncation` | At most 1% of task turns are `tool_call_truncated` | A real agent client would see the same empty replies. The report lists them by conversation, plus the tasks a spiral stopped |
| `http_errors` | No HTTP error, pre-stream refusal or mid-stream error frame | |
| `timeouts` | None (no byte for `--stall-timeout` 900 s, or a request over `--request-timeout` 1,800 s) | |
| `server_alive` | The run never stopped on `--max-consecutive-errors` (10) unanswered requests in a row | A dead server ends the run cleanly instead of failing every task until `--max-hours` |
| `vram_flat` | Per card, the high-water mark (maximum) of the last third of the session is less than 80 MiB and less than 3% above that of the middle third | The first third is warm-up: the device expert cache fills as experts are first routed. Allocator memory is a high-water mark that steps up and then stays: the S3 3060 went from 7,625 to 8,041 MiB, including +64 MiB steps at about 90 and 135 min, while the 4090 stayed flat. Such a step adds 64 MiB between thirds and passes; a steady 100 MiB/h leak adds about 100 MiB an hour apart and fails. Limitations: a 50 MiB/h leak (150 MiB over 3 h) cannot be told apart from allocator steps in a 3-hour run, and two +64 MiB steps inside the last third would fail. Medians per third, the band, a Theil-Sen slope over the last half and the previous verdict's numbers are reported and do not gate |
| `rss_growth` | Server `RssAnon`: the high-water mark of the last third is less than 100 MiB above that of the middle third | Needs `--server-pid`. The S3 run's RssAnon climbed from 4.9 to 6.7 GB in about 45 min, then oscillated between 5.9 and 7.5 GB: a plateau. An oscillation reaches the same peak in both thirds when its period is under a third of the run. On a leak, the last third's peak is higher by the rate times the gap between the two thirds' last peaks, which is at least 30 min for periods up to 60 min. So a 300 MiB/h leak adds at least 150 MiB; the self-test measured +183 MiB at the least over 120 random oscillations, against +11 MiB at most without the leak. Slower oscillations (period over a third of the run) cannot be judged; run at least three periods. `RssAnon` because `VmRSS` also counts the mapped GGUF pages each expert touches. `VmRSS`, the medians and the Theil-Sen slope are reported |
| `recall` | Every probe and the needle answered correctly | |
| `compactions` | 2 or more | The soak must cross compactions to test them |

A run shorter than `--t-memory-min-hours` (1.5 h of readings), or with fewer than 30 readings in a third, cannot judge memory: both memory verdicts read NO DATA. The overall result is then INCOMPLETE (not FAIL, unless something else failed), and the report says the run was too short to judge memory. The short dry run ends this way by design. A run that stopped early (STOP file, signal, dead server) and was not resumed to its end is labelled partial.

The run writes `summary.json` (machine-readable: verdicts, totals, quarters, per task, per conversation, probes, compactions) and
`report.md`, and prints the verdict table. Exit code: 0 all pass, 1 a verdict failed or the run is INCOMPLETE, 2 the reservation or wire check refused the run, 4 the server died,
3 stopped (resume it). A flagged reply's record keeps both ends of its content and the tail of its reasoning, so a false positive
can be judged.
`--report-only` recomputes both from the records. `--rescore <events.jsonl>` recomputes every verdict offline from any events file (with the `samples.jsonl` beside it), including one written by an earlier version of the harness, and writes `summary-rescored.json` and `report-rescored.md` to `--out` or beside the file, leaving the run's own summary alone. When the run's own `summary.json` is beside the file, it prints the old and the new verdicts side by side. `--t-*` options override the thresholds as in a live run, and the thresholds used are printed. The new logic applies to old files: cut tool calls are reclassified from `finish_reason`, `completion_tokens` and `max_tokens`, and the memory verdicts are recomputed from the samples.

## Self-test (no model)

```bash
python3 tools/qwen4-soak/selftest.py --out /tmp/soak-selftest
```

It checks the tasks (each seed fails, each reference passes, the mutation suite kills 7 of 7), the detectors on known text, then a
clean run against the mock that a STOP file interrupts part-way (mid-task) and `--resume` finishes: every verdict must pass, the
event log must hold each record once, and the ticket, decision and needle probes must run. Then one run per verdict with a fault
aimed at it. That verdict must fail, and every other verdict must pass, except the listed direct consequences. A fault that
kills the server must stop the run with exit 4.

Then the guards, each shown to trigger:

- Memory that grows only during the warm-up passes.
- A server without a usage frame aborts the run with exit 2.
- A `--context-limit` above the server's reservation is refused with exit 2.
- The dry-run options compact inside the reservation.

It also checks that the model's code is bounded: an output flood is killed and capped, an overrun snippet is killed, and a
6 GiB allocation fails (POSIX only). It takes about five minutes. Results: `selftest.md` and `selftest.json` in `--out`.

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

**Dry run first** (about 15 to 30 minutes, the model loads on its first request): two tasks, no control arm, 30 requests, a
compaction forced every 8 requests. It proves several things before three hours are spent:

- the server's reservation check (exit 2 if `--context-limit` is above it);
- the wire format (exit 2 if `usage`, `timings` or `cached_tokens` is missing);
- the sampler;
- the placement;
- the compaction path: the probes and needle, then the summary, in the task turns' thinking mode (the report should list no thinking-mode switches).

```bash
cd $WT && timeout 3600 python3 tools/qwen4-soak/long_session.py --base-url http://127.0.0.1:$PORT --model $GGUF \
    --context-limit 32768 --server-pid $(cat $W/logs/server.pid) --tasks t01_slugify,t02_stock_bug --no-control \
    --compact-every 8 --max-turns 30 --out $W/dry 2>&1 | tee $W/logs/dry.log; echo "dry exit ${PIPESTATUS[0]}"
grep -E "Placement for|attention caches reserved|Loaded GGUF Qwen4|Qwen4 stage" $W/logs/server.log | tail -6
```

Go on only if the dry run did not exit 2, the log shows `Placement for '...': Split on cuda+cuda:1`, and the caches line says
`reserved for 32,768 tokens (set by vram.textContextTokens)`. In `$W/dry/report.md`, check:

- at least one compaction, with `Fallback` False;
- `recall` PASS;
- no `http_errors`;
- the reply lengths: how often thinking reaches `max_tokens` (`finish_reason` `length`) is the first real measurement of that.

The dry run's quality verdict reads NO DATA (no control arm); that is expected. Malformed calls the engine dropped are logged
only at Debug; `grep -c "Malformed model output" $W/logs/server.log` counts them if the server runs at Debug level.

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
