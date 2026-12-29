# Internal attention audit, 2026-11-21

The audit at `ab67d61f6` classified 41 groups. Five had no callers, eleven required migration, five were public
adapters and twenty had distinct behavior. The [compatibility ledger](../../../docs/ATTENTION_COMPATIBILITY.md)
covers public behavior. Treat original file offsets and counts as historical.

## Changes after the audit

- #1039 and #1043 removed unused Vulkan members and diagnostics (V1, D1, D2, D4, D9).
- #1044 and #1046 consolidated Vulkan stride and admission logic (V2–V4). #1058 renamed the surviving pair
  `OperandStrides` and `WriteOperandStrides`.
- #1048, #1050, #1052, #1054 and #1056 migrated model helpers M1–M8. The last three reported matching CUDA
  generation rows and counts. The source audit itself ran no generation.

## Evidence by owner

- [Method, limits, CPU and Core](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/internal-duplicates.md#L43-L89)
- [CUDA kernels and Vulkan shader callers](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/internal-duplicates.md#L90-L125)
- [Internal diagnostics and model helpers](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/internal-duplicates.md#L126-L164)
- [Deletion build, retained public adapters and behavior changes](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/internal-duplicates.md#L165-L215)
- [Unconfirmed leads and unexamined paths](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/internal-duplicates.md#L216-L284)

Keep public Boolean overloads, call factories, config flags, launch helpers and diagnostics compatible.
A reachable entry point alone establishes neither artifact freshness nor numerical equivalence.
