# Block-sparse attention on an RTX 3060 (2026-11-27)

CUDA `IBackend.BlockSparseAttention` beside `ScaledDotProductAttention` on the same device-resident operands, at token grids of
LongCat-Video's 720p refinement, head dim 128, sparsity 0.9375 and 4×4×4 blocks.

- Commit `c665f9ca8`, RTX 3060 12 GB, driver 610.88, Windows 11, .NET 10 Release, default engine settings (TF32 allowed for
  dense F32, cuDNN on). No other test or inference process on the card; its processor was busy with other work.
- One untimed call, then the median of three synchronized calls. Output in the operands' dtype.
- `dotnet test tests/HartsyInference.Core.Tests -c Release --filter FullyQualifiedName~BlockSparseAttentionSpeedTests.BlockSparseBesideDense`

| Token grid (T×H×W) | Tokens | Heads | Key blocks read | Operands | Block-sparse | Dense | Dense / block-sparse |
|---|---|---|---|---|---|---|---|
| 12×44×80 | 42,240 | 32 | 41 of 660 | F32 | 878 ms | 9,280 ms | 10.6 |
| 12×44×80 | 42,240 | 32 | 41 of 660 | BF16 | 834 ms | 8,373 ms | 10.0 |
| 48×44×80 | 168,960 | 8 | 165 of 2640 | F32 | 3,478 ms | 31,828 ms | 9.2 |
| 48×44×80 | 168,960 | 8 | 165 of 2640 | BF16 | 3,492 ms | 34,143 ms | 9.8 |

The 48-frame case fits eight heads on 12 GB. Dense route IDs were unrecorded. Sparse uses F32 internally and an
estimated 34 MiB workspace at this size. The timings do not establish output quality.

## CUDA tile layout

The attention stage alone, F32, 12×44×80 with 8 heads and 41 blocks read, synthetic selection, median of three. Each row is one
build of the kernel with other tile constants.

| Query rows × key rows a block | Threads sharing 4 query rows | Time |
|---|---|---|
| 64 × 64 | 16 | 282 ms |
| 64 × 64 | 32 (adopted for head dim 32 and up) | 207 ms |
| 64 × 16 | 16 | 219 ms |
| 64 × 32 | 32 | 257 ms |
| 32 × 32 | 16 | 433 ms |

Two query rows gave 288 ms at 64×64 and 320 ms at 64×32. Head dimension 16 uses groups of 16 threads.

## Vulkan

`IBackend.BlockSparseAttention` on Vulkan, same card, driver, options and head dim, output in the operands' dtype.

- Commit `39a037a11`, Windows 11, .NET 10 Release. One untimed call, then the median of three synchronized calls.
- One case per run, smallest first:
  `dotnet test tests/HartsyInference.Core.Tests -c Release --filter "FullyQualifiedName~BlockSparseAttentionSpeedTests.VulkanBlockSparse&DisplayName~heads: 32"`

| Token grid (T×H×W) | Tokens | Heads | Key blocks read | F32 | BF16 |
|---|---|---|---|---|---|
| 4×44×80 | 14,080 | 1 | 13 of 220 | 20.7 ms | 16.7 ms |
| 4×44×80 | 14,080 | 4 | 13 of 220 | 45.0 ms | 43.4 ms |
| 12×44×80 | 42,240 | 8 | 41 of 660 | 795 ms | 784 ms |
| 12×44×80 | 42,240 | 32 | 41 of 660 | 3,182 ms | 3,179 ms |

No reference comparison or 48-frame measurement. The 32-head Vulkan case was 3.6× the CUDA time. Cause unknown.

### Device losses in earlier runs

No Vulkan dense comparison is reported. Two earlier timing runs on this card (2026-11-27, driver 610.88, default watchdog
settings) failed with `ErrorDeviceLost`, and the driver logged event `nvlddmkm` 153 for each. Both losses surfaced during a
dense attention call.

| Commit | Grid, heads | Returned and logged a figure before the loss | Call in progress when the loss surfaced |
|---|---|---|---|
| `1feb4e55c` | 12×44×80, 8 | block-sparse F32 | dense, F32 operands |
| `5d27c0979` | 4×44×80, 1 | block-sparse F32 and BF16, dense F32 | dense, BF16 operands |

Both losses surfaced in dense calls after sparse execution. The cause remains unknown. Run isolated Vulkan sparse cases,
smallest first, and check the driver log.
