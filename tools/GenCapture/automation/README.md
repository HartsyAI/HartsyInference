# Reviewing exact generation comparisons

Use the [generation capture procedure](../../../docs/VERIFICATION.md#generation-captures)
with the strict GenCapture comparator from [PR #2103](https://github.com/HartsyAI/HartsyInference/pull/2103).
That version or a later compatible build must be installed first. Record the main and candidate commit IDs, model and
input SHA-256 values before generation. Build both arms at those revisions. Save logs, commands,
decoded outputs, measurements and a manifest for each run. Use one prompt and seed for a
repeatable workload. Alternate baseline and candidate on the same device at least twice.

Use `cli-exact` for identical CLI generations. The [direct runner policies](RUNNERS.md)
also check expected state transitions and designated output changes against real references.
This workflow has no tolerance override. For changed outputs or unrepresented endpoints
(including unscored text outside the [mapped Qwen4](RUNNERS.md#mapped-qwen4),
[dense Qwen3.5 Q8](RUNNERS.md#qwen35-eager-q8) and [initial Inkling 2 Mini](RUNNERS.md#inkling-2-mini-initial-integration) policies), keep the PR
in draft until an endpoint-specific policy is approved and implemented. Define the
expected result, independent reference, metrics and acceptance limits before testing. Retain evidence
from the affected path. An unrelated exact generation cannot stand in for that comparison.

For the CLI, choose a generated PNG, WAV or text score TSV as the required output. The comparator also
checks additional numerical dumps in the capture directories, but a tensor alone is insufficient.
Save the actual CLI argument array in JSON alongside **every** directory, for example
`base1.command` next to `base1/`. Use the same explicit `--backend` selector as the
manifest (`cpu`, `cuda` or `vulkan`, with an optional GPU index). Use the `image` command
for PNG, or `speak`, `music` or `live-music` for WAV. Record any applied settings file in the
manifest. When using isolated settings, pass the same `--settings-file /captures/settings.json`
to the generation CLI and to `hartsy-gencapture manifest` for each run. The command must
match the recorded file path and have a digest.
A null file digest means no settings file was used. Every run additionally requires
the same digest of the file setting and CLI arguments, including `--set` overrides. The
comparison ignores launcher and build paths, output paths and the teacher-forcing argument.
Keep other paths and argument order identical across runs.

GenCapture records an empty kernel inventory on CPU and the device kernel filenames and
hashes on CUDA or Vulkan. The receipt hashes the sorted filename and hash pairs. Repeated
runs of each revision must use the same inventory. A candidate may intentionally ship
different kernels from main. Review the changed artifacts alongside the outputs.

For text, include a nonempty decoded `reply.txt` alongside the TSV in **every** manifest.
Include the `text` command and its `--scores-out` option.
The receipt records the command hash and whether it supplied `--teacher-force`. Generate
each baseline and at least one candidate freely. Other candidate runs may use teacher forcing.

## Local verification

Create a plan outside the checkout. Use your own hashes and measurements. Directory names
are relative to the plan. Record the peak host working set in bytes and peak device memory
in bytes. Use `null` for device memory only on CPU. Include each changed repository file
in the relevant workload's `coverage.paths`. Describe the exercise and its limits, including
unavailable devices. Set `coverage.proof` to a nonempty file relative to the plan containing
the actual affected-path measurements, reference comparisons and build records. The local
tool binds its SHA-256 into the receipt. Inspect and retain this file with the raw captures.

```json
{
  "baseline": "FULL_MAIN_SHA",
  "candidate": "FULL_PR_SHA",
  "modelSha256": "CHECKPOINT_SHA256",
  "inputsSha256": "INPUT_SHA256",
  "required": "text.tsv",
  "evidence": "retained capture location available to the reviewer",
  "coverage": {
    "paths": ["src/HartsyInference.Engine/InferenceEngine.cs"],
    "policy": "cli-exact",
    "exercise": "Cold-load Qwen and compare decoded replies, scored IDs and log probabilities",
    "limits": "CPU only, one greedy prompt, exact equality required",
    "proof": "results.log"
  },
  "pairs": [
    {
      "baseline":  {"dir":"base1", "wallMs":3100, "peakRamBytes":4000000000, "peakVramBytes":null},
      "candidate": {"dir":"cap1",  "wallMs":3200, "peakRamBytes":4000000000, "peakVramBytes":null}
    },
    {
      "baseline":  {"dir":"base2", "wallMs":2900, "peakRamBytes":4000000000, "peakVramBytes":null},
      "candidate": {"dir":"cap2",  "wallMs":3000, "peakRamBytes":4000000000, "peakVramBytes":null}
    }
  ]
}
```

```bash
node --test tools/GenCapture/automation/receipt.test.mjs tools/GenCapture/automation/runner.test.mjs
node tools/GenCapture/automation/create.mjs /captures/plan.json /path/to/hartsy-gencapture > /captures/receipt.json
```

The local command runs the comparator on each pair. Keep the receipt with the captures.
The receipt contains their hashes and measurements. It cannot establish that a claimed
binary actually ran or that a generated answer, image or audio clip is acceptable.

## Maintainer review

Inspect the actual outputs for quality. Verify the build revisions, command lines, checkpoint,
inputs, generation logs, wall times and peak memory against the retained files. Check that the
workload exercised the changed path on every applicable backend. Run the local command
yourself on the retained captures. Confirm that each changed file maps to the right workload,
including tests and documentation. The workflow checks the path list against GitHub, while the
reviewer determines whether the workload actually exercised the change. Never submit secrets
or sensitive paths in the receipt.

Once the workflow is deployed, a maintainer who completed those checks can dispatch
**Generation evidence** on main with the PR number, the generated JSON and the output review
confirmation. For a change requiring several workloads, submit a JSON array of the receipts
in one dispatch. All workloads must pass and together cover all changed files. The input must
fit within 48,000 bytes. Each workload needs distinct capture manifests and direct-runner
traces. Assign CUDA and Vulkan source files to workloads on the corresponding backend.
The trusted workflow archives the receipt, checks the two live commit IDs again
and sets `generation-evidence-reviewed` on the tested PR head. A new head needs a new review.
Advancing main marks old comparisons pending. Rebuild and rerun when either revision changes.

To enforce the status at merge, a repository administrator must require
`generation-evidence-reviewed` from GitHub Actions and up-to-date branches in main's rules.
The workflow alone does not change branch protection or perform a merge.
