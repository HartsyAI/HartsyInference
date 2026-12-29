# GPU verification

Build `tools/OpParity` and `tools/GenCapture` with `dotnet build`. Run the built executables below
from their output directories or add them to PATH. Keep fixtures and captures outside the checkout.

## Op parity

```bash
hartsy-opparity list --op all
# Before changing code, record on each applicable backend
hartsy-opparity record --op attention --backend cuda --fixtures /data/fixtures
# On the final candidate
hartsy-opparity check --op attention --backend cuda --fixtures /data/fixtures --require cuda
# For device cases, also check the recorded inputs against the CPU implementation or case oracle
hartsy-opparity check --op qkvdecode --backend cuda --fixtures /data/fixtures --also-host
```

[Cases](../tools/OpParity/Cases/) supply seeded inputs and a rule. Record stores input and output
safetensors plus `manifest.json` under `{fixtures}/{family}/{case}/{backend}/`.
The manifest identifies commit, device, kernel hashes, settings, fixture hashes and acceptance rule.

- `BitIdentical` and `Tolerance` compare to the same backend's baseline. One build tested against itself
  checks repeatability only. Define absolute and relative tolerances before looking at errors.
- `HostReference` and newly supported cases compare to the CPU oracle. Use this for deliberate semantic
  corrections and document expected differences. Only `MayBeNonFinite` outputs may contain non-finites.
- Still unsupported cases skip or fail when required via `RequiredBackends` or `--require`.
  Inspect counts and changed kernel hashes. Report omissions explicitly.
- Add `--also-host` to an explicit device check for shuffle, rotary, qkvdecode, normmod, gating, guidance, point
  and neighborhood. Record that family first. Both the original fixture comparison and the host
  comparison must pass. The host receives a fresh copy of the same saved inputs, including in-place
  operands. Cases judged solely against a host reference use those same saved inputs when available
  and run that check once. A CPU case without a separate oracle fails when this flag is set.
- Match the numerical settings on both sides. For the F32 gating projections, record and check with
  `numerics.noTf32=true`, `numerics.gemmF16=false` and `numerics.highPrecisionGemm=true`. Confirm
  `Tf32Gemm=False` and `HighPrecisionGemm=True` in both CUDA logs. Default TF32 can exceed the host
  error limits even when the device fixture matches exactly. Report default-precision results separately.

## Generation captures

For a PR, use the [generation review procedure](../tools/GenCapture/automation/README.md) to
record changed paths, coverage limits, timing, memory and the supporting evidence before
requesting review. A direct service runner can capture the actual model output and state
transitions for operations the CLI does not expose.

Use [matched A/B runs](Agents/AGENTS.md#generation-ab). Keep an empty directory for each arm
of each pair. Alternate baseline and candidate at least twice. Before running, pin both full
commit IDs, the checkpoint, the input file and the numerical limits. Save timings and resource
measurements alongside the directories. Keep only the outputs to compare inside them.
If the generator uses `--settings-file FILE`, pass that same option and path to
`hartsy-gencapture manifest` so the capture records the isolated settings digest.

```bash
# BASE_CLI and CAP_CLI are fresh executables from BASE_SHA and CAP_SHA. MODEL is a checkpoint file.
set -e
mkdir base cap
printf '%s\n' 'Describe how rain forms.' > prompt.txt
"$BASE_CLI" text -m "$MODEL" --backend cpu --temperature 0 --seed 1 --prompt-file prompt.txt --scores-out base/text.tsv -q > base/reply.txt
hartsy-gencapture manifest --dir base --backend cpu --commit "$BASE_SHA" --model "$MODEL" --inputs prompt.txt
"$CAP_CLI" text -m "$MODEL" --backend cpu --temperature 0 --seed 1 --prompt-file prompt.txt \
  --scores-out cap/text.tsv --teacher-force base/text.tsv -q > cap/reply.txt
hartsy-gencapture manifest --dir cap --backend cpu --commit "$CAP_SHA" --model "$MODEL" --inputs prompt.txt
hartsy-gencapture compare --baseline base --candidate cap --require text.tsv \
  --baseline-commit "$BASE_SHA" --candidate-commit "$CAP_SHA" --logprob-tol 0
```

For PR evidence use `--require` with a relative numerical output name. The comparison checks both
manifests, distinct expected commits, matching checkpoint and input SHA-256, backend, device,
settings file contents and output inventory. Each output must still match its recorded hash.
Zero-only primary tensors, black primary images, silent primary audio and missing score rows fail.
Use a representative nonzero workload. Auxiliary files may compare by hash.
Without `--require`, `compare` remains available for exploratory cross-device and repeatability checks.

The manifest records what the operator supplies after generation. It cannot prove which binary
ran, validate its console log, or recover CLI overrides. Record the full commands and retain
the logs and outputs. For multiple input assets use a pinned file listing their hashes and settings.
For GPU runs, run the manifest command alongside each arm's kernel set.

Compare forced and top token IDs and their log-probabilities.
The TSV omits full-vocabulary logits. For other modalities capture PNG with `hartsy image`,
WAV with `hartsy speak`, or layer dumps via supported `diagnostics.*DebugDir` settings.
Defaults are `--png-levels 0`, `--pcm-lsb 1` for 16-bit PCM and `--logprob-tol 1e-3` for scores.
F32 binaries and floating-point safetensors must meet `--max-abs 1e-4` or `--max-rel 1e-3`.
Use zero for both to require exact numerical agreement. Integer tensors must match exactly.
Other files compare by hash.

Report both summaries, device, commits, kernel hashes and artifact paths. Record
[parity evidence](Checklists/PARITY_VERIFICATION.md) only for what actually ran.
