# Reviewing exact generation comparisons

Use the [generation capture procedure](../../../docs/VERIFICATION.md#generation-captures)
with the strict GenCapture comparator. Record the main and candidate commit IDs, model and
input SHA-256 values before generation. Build both arms at those revisions. Save logs, commands,
decoded outputs, measurements and a manifest for each run. Use one prompt and seed for a
repeatable workload. Alternate baseline and candidate on the same device at least twice.

The receipt checks exact numerical agreement and identical bytes for the required output
across all runs. A legitimate change to output values needs a different approved comparison
policy. This workflow has no tolerance override.

## Local verification

Create a plan outside the checkout. Use your own hashes and measurements. Directory names
are relative to the plan. Record the peak host working set in bytes and peak device memory
in bytes. Use `null` for device memory only on CPU.

```json
{
  "baseline": "FULL_MAIN_SHA",
  "candidate": "FULL_PR_SHA",
  "modelSha256": "CHECKPOINT_SHA256",
  "inputsSha256": "INPUT_SHA256",
  "required": "text.tsv",
  "evidence": "retained capture location available to the reviewer",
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
node --test tools/GenCapture/automation/receipt.test.mjs
node tools/GenCapture/automation/create.mjs /captures/plan.json /path/to/hartsy-gencapture > /captures/receipt.json
```

The local command runs the comparator on each pair. Keep the receipt with the captures.
The receipt contains their hashes and measurements. It cannot establish that a claimed
binary actually ran or that a generated answer, image or audio clip is acceptable.

## Maintainer review

Inspect the actual outputs for quality. Verify the build revisions, command lines, checkpoint,
inputs, generation logs, wall times and peak memory against the retained files. Check that the
workload exercised the changed path on every applicable backend. Run the local command
yourself on the retained captures. Never submit secrets or sensitive paths in the receipt.

Once the workflow is deployed, a maintainer who completed those checks can dispatch
**Generation evidence** on main with the PR number, the generated JSON and the output review
confirmation. The trusted workflow archives the receipt, checks the two live commit IDs again
and sets `generation-evidence-reviewed` on the tested PR head. A new head needs a new review.
Advancing main marks old comparisons pending. Rebuild and rerun when either revision changes.

To enforce the status at merge, a repository administrator must require
`generation-evidence-reviewed` from GitHub Actions and up-to-date branches in main's rules.
The workflow alone does not change branch protection or perform a merge.
