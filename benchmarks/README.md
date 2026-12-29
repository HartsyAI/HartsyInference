# Community benchmarks

Run a frozen workload on your own GPU, keep every trial and output, then submit the evidence by PR.
The [explorer](https://hartsyai.github.io/HartsyInference/) shows reviewed, merged, intact campaigns.
Its [dataset](https://hartsyai.github.io/HartsyInference/summary.json) and
[README image](https://hartsyai.github.io/HartsyInference/overview.svg) are generated from the same records.

## Run and contribute

Use .NET 10 and a clean commit, or a self-contained [runner release](https://github.com/HartsyAI/HartsyInference/releases)
with all adjacent libraries, Ptx and Spirv. Replace `<commit-sha>` with the full hash. On Windows publish for `win-x64`
and invoke `hartsy-bench.exe`. Use `list` to see suites. Run one campaign per device at a time.

```bash
git rev-parse HEAD
dotnet publish benchmarks/HartsyInference.BenchmarkRunner -c Release -r linux-x64 --self-contained true -p:BenchmarkRevision=<commit-sha> -o artifacts/linux-x64
./artifacts/linux-x64/hartsy-bench doctor --device cuda:0   # also prints the attestation and any other GPU tenants
./artifacts/linux-x64/hartsy-bench fetch --suite standard-v1 --cache benchmark-cache
./artifacts/linux-x64/hartsy-bench run --suite standard-v1 --device cuda:0 --cache benchmark-cache --output benchmark-runs/run-1
./artifacts/linux-x64/hartsy-bench validate --input benchmark-runs/run-1
./artifacts/linux-x64/hartsy-bench export --input benchmark-runs/run-1 --bundle benchmark-runs/run-1.zip
```

- Select an explicit GPU ordinal (`cuda:0` or `vulkan:0`). `doctor` checks that backend. CPU and software Vulkan are diagnostic only.
- Cache precedence is `--cache`, `HARTSY_BENCH_CACHE`, then `~/.cache/hartsy-bench`. Place existing files under
  `<cache>/<sha256>/<file>`. `fetch` verifies sizes and hashes.
- Standard execution allows 30 minutes after download. `--minutes` changes the budget only. `resume` accepts the same options
  and adds another window if binaries, settings and device still match. Keep failed, unsupported, OOM and skipped attempts.
- Inspect text, images and JSON before submission. The bundle includes structured failures and hashed device identity.
  Worker logs stay local. Weights and credentials are excluded.

With Git, authenticated `gh` and an existing public fork, this command publishes a staging Release and opens a
two-file metadata PR from an isolated worktree. On interruption keep the staging Release and worktree for recovery.

```bash
./artifacts/linux-x64/hartsy-bench submit --input benchmark-runs/run-1 --bundle benchmark-runs/run-1.zip --repository . --fork YOUR_LOGIN/HartsyInference
```

For manual submission, consult the top-level `--help`: upload the ZIP yourself,
then use `submission --input ... --bundle ... --output benchmarks/submissions --staging <release-url>`.

## Protocol and interpretation

| Suite | Workloads | Sessions | Public comparison |
|---|---|---:|---|
| quick-v1 | Qwen3 4B Q4_K_M, short context | 1 | No; diagnostic only |
| standard-v1 | Qwen3 short and long context; SD 1.5 FP16 at 512² | 3 per case | Complete cases only |
| extended-v1 | Standard cases plus SD 1.5 FP16 at 768² | 3 per case | Separate suite; 120-minute default budget |

[Manifests](suites/) pin inputs, assets, revisions, shapes and seeds. Preserve precision, dimensions and lengths under pressure.
Each fresh worker runs two warmups and five fixed inputs. The first request includes loading and excludes startup and hashing.
Text is greedy with thinking, graphs and speculation off, natural EOS and a 128-token cap. Image uses Euler, normal schedule,
CFG 7.5, batch one and 20 steps.

- [Validation](schemas/) checks cross-file consistency and recomputes latency, TTFT and decode rate
  `(tokens - 1) / (last - first)` from native timestamps. Prefill includes first sampling. Image latency ends at returned RGB.
  Encoding, hashing and quality checks occur outside warm timing. Inspect outputs separately for correctness.
- Host memory is cumulative worker peak. CUDA telemetry samples device-wide VRAM, utilization, clocks, power, temperature
  and throttling. Match `nvidia-smi` by UUID. Attestation includes power, clocks, persistence and ECC. Unattested runs
  pool separately. CPU and Vulkan omit telemetry.
- CUDA refuses an occupied device unless `--allow-shared-device` is set. Other tenants affect sampled memory.
  Sessions with a new tenant or excess hardware or thermal slowdown stay in the evidence and out of publication.
  Cool the card between campaigns.

The explorer groups identical suite, case, engine revision, backend, GPU capacity/name, driver, OS/runtime,
attested power profile, settings, native libraries and binary hashes. Each session contributes its warm-input median; each physical
GPU contributes the median of its sessions; the chart reports the median across those GPUs. Repeated uploads
use the earliest accepted campaign for that cohort, never the fastest. The 95% interval is a deterministic
2,000-resample percentile bootstrap across GPUs. A single GPU has no population uncertainty estimate.
First-request latency, TTFT, decode rate and all attempts remain in the downloadable evidence.

## Review and publication

1. The trusted base check validates two metadata files (≤2 MiB), a GitHub Release ZIP (≤256 MiB), hashes and outputs.
2. Inspect provenance and outputs. Run **Review benchmark evidence** on `main` with the PR number and confirmation.
   It checks engine ancestry, mirrors the ZIP and binds an immutable receipt to the PR head. Review again after any push.
3. Merge that head. **Publish benchmark explorer** validates archives, deploys Pages and checks weekly. Missing or
   corrupt bundles are excluded. **Withdraw benchmark evidence** appends a receipt. Republish for immediate withdrawal.
4. Enable Pages through Actions and require `benchmark-evidence-reviewed` on main. See [workflows](../.github/workflows/).

## Extend without breaking comparisons

Version published workload changes. Pin every asset. Add Engine adapters, output checks, request settings, timing boundaries
and failure states for new modalities. Keep validators for old schemas. The current runner handles text and image.

## Historical and diagnostic tools

[Historical scoreboards](scoreboards/), [attention experiments](attention/) and [numerical parity](../docs/Checklists/PARITY_VERIFICATION.md)
have separate protocols. Use their own dated hardware and workload limits.
