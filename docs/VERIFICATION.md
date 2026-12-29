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

## Generation captures

Use [matched A/B runs](Agents/AGENTS.md#generation-ab). For text, score the same tokens.
Use the same filename inside each capture directory.

```bash
# Baseline
hartsy text -m MODEL --seed 1 --scores-out base/text.tsv "prompt"
hartsy-gencapture manifest --dir base --backend cuda
# Candidate
hartsy text -m MODEL --seed 1 --scores-out cap/text.tsv --teacher-force base/text.tsv "prompt"
hartsy-gencapture manifest --dir cap --backend cuda
hartsy-gencapture compare --baseline base --candidate cap --max-abs 1e-4 --max-rel 1e-3 --png-levels 0 --pcm-lsb 1 --logprob-tol 1e-3
```

Replace MODEL and the example limits. Compare forced and top token IDs and their log-probabilities.
The TSV omits full-vocabulary logits. For other modalities capture PNG with `hartsy image`,
WAV with `hartsy speak`, or layer dumps via supported `diagnostics.*DebugDir` settings.
Compare decoded PNG levels, 16-bit PCM, F32 binaries and safetensors by their applicable limits.
Other files compare by hash.

Report both summaries, device, commits, kernel hashes and artifact paths. Record
[parity evidence](Checklists/PARITY_VERIFICATION.md) only for what actually ran.
