# CPU and GPU expert placement

[ExpertScheduler.Plan](../src/HartsyInference.Core/Moe/ExpertScheduler.cs) assigns rows by expert and pins
residents without uploading. Preserve expert-major row order and destinations across placements.
Compare using the [MoE correctness contract](MOE_ARCHITECTURE.md#correctness-contract).

## Offload

- [MoeExpertOffload](../src/HartsyInference.Core/Moe/MoeExpertOffload.cs) uses cached device weights for
  residents. Eligible misses stream to GPU at `StreamRowThreshold` (default 16 rows) or without a host runner.
  Smaller misses can run via `PackedExpertHostRunner`. A host-only miss policy constrains both paths.
- Gather host rows before device work for overlap. Combine with distinct rows per scatter-add.
  Grouped offload instead uses a device pointer table and temporary uploads if memory permits.
  Check `GroupedDeclines` for fallback. Split Qwen4 stages own separate budgets and only their local layers.
- Admit misses into free room first. When full, [residency scores](EXPERT_CACHE.md) govern swaps.
  Defaults are score ≥8 and at most one swap per layer per step.

## Reference and asynchronous handoff

`HeterogeneousExpertExecutor` uses `IExpertDeviceRunner` and the F32 reference. A reference runner tests
placement and layout. Validate real device numerics separately. The synchronous device runner must finish
host output before returning.

A future asynchronous adapter needs an event after routing and activation writes. Wait before CPU work.
Use pinned host output or a synchronous pageable copy. Queue the copy after device writes and combine only
after the copy. Tag each handoff with a monotonic sequence number. Acknowledge before buffer reuse.
Test duplicate acknowledgements, premature reuse and in-flight cancellation on device.
