# Attention evidence by question

These reports describe specific revisions. For new work use [the protocol](../README.md)
and [support matrix](../../../docs/ATTENTION_SUPPORT.md). The [original plan](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/proposed-queue.md)
maps the historical PR and K-series numbers to their gates.

| Question | Evidence |
|---|---|
| What executed on the 3060? | [Initial report](pr01-local-3060.json), [Python-only Kitchen lock](k0-windows-3060.lock.json), [probes](k0-runtime-index.json) |
| Which baseline is valid? | [4090 audit](pr01-4090-review.md), [Krea identity](pr02-semantic-progress.md), [planner extraction](pr03-mechanical-progress.md), [Qwen-only decision](pr12-qwen-primary.md) |
| Where does attention run? | [Consumers](consumer-audit.md), [internal duplicates](internal-duplicates.md) |
| Which Vulkan calls changed? | [Tiled F32 A/B](vulkan-tiled-f32-ab.md), [workloads](vulkan-tiled-default-workloads.md) |
| How did sparse attention compare? | [3060 timings and device losses](block-sparse-3060.md) |
| What remains on Blackwell? | [5090 partial gate](blackwell-5090-gate.md) |

## Fixture API review correction

A dense adapter cannot certify tree/step merge, Sol, Sage or decode semantics. Rejected unsupported fixtures and
missing native extensions count as unvalidated. The original Sol D64 classification was corrected to negative admission.
[Fixture rerun](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/README.md#L22-L39) passed 187 Core CPU cases per target including 27 fixtures. The F32 pilot's 8.06e-8
relative L2 used an unreviewed threshold. An unrelated memory-pressure timing case failed. No complete parity or
paired performance result follows from this pilot.
