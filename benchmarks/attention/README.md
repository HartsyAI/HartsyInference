# Attention evidence program

The frozen endpoints, baseline/Kitchen revisions and statistical constants live in [protocol.json](protocol.json).
The independent semantic authority remains [the attention contract](../../docs/ATTENTION_CONTRACT.md).
These tools complement [OpParity and GenCapture](../../docs/VERIFICATION.md) and the existing
[benchmark runner](../README.md); the community suites are different workloads and cannot replace the primary endpoints.

## Build identities

Check out `baseline_commit` in a detached worktree. Build the same harness against each production root.

```bash
dotnet build benchmarks/HartsyInference.GpuBenchmarks -c Release -f net10.0 \
  -p:AttentionProductionRoot=/absolute/path/to/pristine-worktree -o /external/evidence/b0-operation
dotnet build tools/GenCapture -c Release -f net10.0 \
  -p:AttentionProductionRoot=/absolute/path/to/pristine-worktree -o /external/evidence/b0-request
dotnet build benchmarks/HartsyInference.GpuBenchmarks -c Release -f net10.0 -o /external/evidence/diagnostic-operation
dotnet build tools/GenCapture -c Release -f net10.0 -o /external/evidence/diagnostic-request
```

Use one framework per output directory. Hash production assemblies, libraries, kernels, tools, fixtures and settings separately.
B0 has no `AttentionEvidence` instrumentation. Allocate bounded host telemetry before observation. Overflow, unfinished writes,
async boundaries and replay need separate checks. Distinguish graph capture from actual replay and planned bytes from measured work.

## Shared fixtures and operation cells

Create a fresh external pilot. Its numerical definition starts unreviewed.

```bash
python benchmarks/attention/evidence.py fixture --id pilot --heads 2 --kv-heads 2 \
  --sq 32 --skv 48 --dim 64 --dtype f16 --precision f16 --legacy-asserted-bounded --out /external/evidence/pilot
python benchmarks/attention/evidence.py verify-fixture /external/evidence/pilot/fixture.json
dotnet /external/evidence/diagnostic-operation/HartsyInference.GpuBenchmarks.dll attention-table \
  --fixture /external/evidence/pilot/fixture.json --arm def-f16 --boundary observe --trials 1 --cohort COHORT \
  --out /external/evidence/result.json
```

Use `HARTSYINFERENCE_BENCH_BACKEND=vulkan` for Vulkan. `observe` discovers a branch and cannot qualify for timing.
Review the route independently and register `--expect-branch ID` for `resident` (device timestamps) or `public`.
`--observe FILE` collects during warmups. Hash, load tensors and compare oracles outside timing. Keep each output immutable.

Match entry, Q/O and K/V dtypes, legacy assertion and explicit catalog grants. Arm knobs cannot grant precision.
For `fa-f16kv` use `--route Flash --dtype f32 --kv-dtype f16`. Causal alignment defaults to bottom right with
`--causal`. Override with `--query-offset`. Confirm split dispatch from actual branch evidence.

OpParity consumes the identical bytes:

```bash
dotnet run --project tools/OpParity -c Release -f net10.0 -- shared-attention \
  --fixture /external/evidence/pilot/fixture.json --backend cuda:0 --out /external/evidence/parity.json
```

Use the same bytes for each oracle. The original C# pilot accepted only ordinary dense calls without specialized operands,
prepared reuse or unsupported options. Verify the current adapter and independent oracle before attributing a specialized result.
`--mandatory true` rejects unreviewed tolerances.

```bash
python benchmarks/attention/evidence.py matrix --kitchen /external/kitchen-K0 --cohort COHORT \
  --out /external/evidence/matrix.json
python benchmarks/attention/evidence.py cell-fixture --matrix /external/evidence/matrix.json \
  --cell tree-merge --out /external/evidence/tree-merge
```

Review native constraints, upstream tests, queried capabilities, transforms and formats per cohort.
Record K0-valid, K0-rejected, K0-invalid and unexecuted cells separately. Missing hardware and failed builds mean unexecuted.
Review exceptions explicitly. Keep patched K1 results separate.

## Isolated Kitchen environment

Build the pinned clean source in a dedicated virtual environment with user site disabled. Retain wheelhouse hashes, dependencies,
compiler logs and `COMFY_CUDA_ARCHS`. Leave shared ComfyUI environments untouched.

```bash
/external/venv/bin/python -s benchmarks/attention/evidence.py lock-environment \
  --kitchen /external/kitchen-K0 --wheelhouse /external/wheelhouse --out /external/evidence/environment.json
/external/venv/bin/python -s benchmarks/python-baseline/bench_attention.py \
  --fixture /external/evidence/pilot/fixture.json --environment /external/evidence/environment.json \
  --api sage --boundary resident --trials 1 --out /external/evidence/kitchen.json
```

`native_ready: false` may still allow public GPU fallbacks. Record the actual path, prepared-state reuse and output precision.
A nonready lock or unreviewed pilot cannot establish matched quality. Omit explicitly dead partial-block Sol rows.
Run `--diagnostics` separately from timing.

## Requests and equivalence

`GenCapture attention-freeze-qwen --model FILE --out DIR` uses the production GGUF tokenizer/template to create
an ordinary request candidate, its rendered token hash and a separately hashed embedded-tokenizer description.
Run it with the pristine tool, then prove natural token-limit completion before accepting the prompt. No raw token
IDs, forced tokens, retained prefix, score collection or teacher forcing enter this primary request.

```bash
dotnet /external/evidence/b0-request/hartsy-gencapture.dll attention-request \
  --workload /external/evidence/qwen/workload.json --backend cuda:0 --lane paged \
  --out /external/evidence/qwen-b0.json
```

Hash the copied protocol and use its warmups. Time the complete public result including request-owned cleanup.
Reject early EOS or changed lengths. Prove replay and batching from traces in their own lanes. Record TTFT, memory and
individual request latency. Pin Krea DiT, encoder, VAE, auxiliaries, seed and recipe. Save PNG and hashes after timing.

`telemetry_check.py` compares pristine, disabled and enabled top-level routes and output hashes. Nested routes, memory
pressure, real-generation identity and overhead need independent evidence.

## Timing, campaign review and shared hardware

Use the exact [protocol](protocol.json): separate device/public/preparation cells, warmups, issue policy,
inferential sessions and independent confirmation. CUDA events use the backend stream. Vulkan uses the reported
timestamp period, validates queue-family valid bits and brackets automatic command-buffer flushes. The current
baseline reader accepts 64 valid bits; other widths are explicitly unmeasured until a reviewed masked reader
exists. Empty-region checks are recorded; a longer controlled-work validation remains required. Timestamp intervals
include host gaps. Never substitute wall timing for an invalid device interval.

`evidence.py statistics --pairs FILE --out FILE` runs the fixed bootstrap. Its `valid` pair flags must come from
reviewed quality/route/cache/memory/cohort evidence. The calculator does not collect or certify those facts.
An inconclusive campaign requires a separately registered replication; keep failed confirmation sessions.

Run one job at a time. On the 4090 use the GPU lock and quiet-window watcher in `run_attention_table.sh`.
Bracket every timed arm. Reject missing counters, authentication failures and foreign activity. Preserve Swarm and shared models.
See [campaign reports](reports/) and [historical 4090 pins](gpu-agent-handoff.md).
