# Planner extraction evidence

Parent `69883e4be8813b1ee35313a4ebdcfbbde1b4ecd6`, production extraction `5b0a1c99c23cd79adf0e6fb45d5032a0fc4b0037`.
The [compatibility checks](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr03-mechanical-progress.md#L7-L30) found 396 identical staged PTX/SPIR-V artifacts.
These results cover organization and dispatch identity only.

## Regression evidence

Six planner tests cover diagnostic planning without launch, refused-format exclusion before admission,
recoverable priority, exception propagation without retry, unsupported calls preserving output, and allocation
growth. The allocation check compares 1,000 versus 10,000 calls with a fixed one-KiB instrumentation allowance;
it does not permit allocation proportional to calls. The Core CPU suite passes all 178 cases after that review change.

The full CPU lane across thirteen projects reports 3,225 passes, two known B0 failures and one skip. The failures
remain `MeshOperateRouteTests.OperationsListsEveryOperationWithItsParameters` and
`MiniMaxH3FlatLayoutResolutionTests.ImageResolverFindsTheVaeAndEncoderInTheModelsRootLayout`.
A reported T5 parity pass has a missing-reference guard and remains unvalidated.

GPU categories ran sequentially on RTX 3060 / SM86 / driver 610.88:

| Project | Reported passes | Failures | Resource skips |
|---|---:|---:|---:|
| Core | 19 | 0 | 0 |
| LLM | 101 | 0 | 19 |
| Diffusion | 18 | 0 | 2 |
| Engine | 12 | 0 | 10 |

Four reported passes are guarded two/eight-GPU NCCL/Kimi cases and remain unvalidated. Resource skips do not
establish real-generation coverage. CPU/GPU tests target net10.0; the net8.0 evidence here is library build and
compiled identity, not a separate net8.0 generation campaign.

[Route and timing smoke](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr03-mechanical-progress.md#L56-L90) included a slower F32 public cell. Desktop samples cannot establish
performance acceptance or real-generation identity.
