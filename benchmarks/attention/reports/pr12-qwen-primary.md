# Qwen3-4B paged decode on RTX 4090

The 2026-11-22 decision designated R as Bfix for Qwen only. R failed [Krea CUDA identity](pr01-4090-review.md).
The measured Qwen latency gap is large, but every paged baseline process retried after OOM.
That conflicts with the frozen memory rule, which was never amended.

| Arm | Commit | What it is |
|---|---|---|
| R | `57b143f004050d484dc1b667ae8d5f91fc82ac22` | The PR 02 correctness pin (P2 in the [GPU handoff](../gpu-agent-handoff.md)) |
| C | `efbd2f6d79781e5665efe6d3716d88a3f49c29b5` | `main` at `e99279b847fc329338e278e88fdf4bf8fcc1e97d` plus the paged pool, the native paged decode and the cost accounting (#989, #990, #991, #992), all since merged |

Workload: the frozen protocol's Qwen primary ([protocol.json](../protocol.json)): Qwen3-4B Q4_K_M, 8,192 prompt
tokens, 128 generated, greedy, seed 42, continuous batching on, a 4 GiB KV pool, two warmup requests, the warm complete
Engine request timed.

## Path proof

| | R | C |
|---|---|---|
| Prompt, generated, finish | 8,192, 128, Length | 8,192, 128, Length |
| Text SHA-256 prefix | 26c68e74a9df5f02 | 26c68e74a9df5f02 |
| Prefill route | `cudnn.causal` x36 | `fa2.causal` x36 |
| Decode route | `flash.decode` x4,608 | `flash.decode.paged` x4,608 |
| `PrefixGather` | 9,288 records, 314,088,357,888 bytes | 72 records, 2,415,919,104 bytes |

These calls came from separate observed runs. The timed runs shared the workload. R reported no prefill/decode breakdown.

## Primary result

15 alternating inferential pairs and five confirmation pairs. All 40 texts matched.

| | Value |
|---|---|
| C/R total, geometric mean | **0.0844** |
| Two-sided 95% interval | 0.0837 to 0.0853 |
| Confirmation session | 0.0832 |
| R total per request | 22,730 to 24,151 ms |
| C total per request | 1,938 to 2,010 ms |
| Peak VRAM, C minus R | -3,689 MiB on average (-2,753 to -4,903) |

R logged one allocation failure, retry and device-memory release per process. C logged none.
The logs cannot place the failure inside warmup or measurement. Add a timed-region marker before rerunning.
Under the literal rule, all 20 primary pairs and 20 batched pairs are invalid. Retain them as observations.
Most of the gain predates #989 and #990. [Original attribution and protocol dispute](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr12-qwen-primary.md#L75-L101).

## Secondary lanes

| CUDA lane | C/R geometric mean | 95% interval | Confirmation | Limits |
|---|---:|---|---:|---|
| Dense | 1.0065 | 1.0021–1.0113 | 1.0104 | Slight slowdown, no OOM, texts matched |
| Two requests | 0.0851 | 0.0832–0.0868 | 0.0841 | All 80 replies matched, same R memory issue |
| Graph | 1.0019 | 0.9990–1.0051 | 1.0119 | 128 replays per arm, matching text within lane, differs from eager |

[Vulkan paged](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr12-qwen-primary.md#L193-L231) produced different text in all five pairs. No comparable speed result.
[CUDA per-lane evidence](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/attention/reports/pr12-qwen-primary.md#L113-L192) includes upper bounds, predictions and route differences.

## Raw results

On the RTX 4090 host, under `/home/hartsy/evidence/attention-4090/attn989-campaign` (`slots/`, `pr12/`, `info/`,
`queue/` and the kernel-check folders). Kept by the GPU session, not in this repository.

| File | SHA-256 |
|---|---|
| `pr12/index-results.tsv` (352 rows: every PR 12 result and status file) | c13cd8533a0fb36d102d74d562af46e83d7e6c9f8137dfaae6fecbe30dd4d2b6 |
| `pr12/schedule.tsv` | 4d2eb7c83b8610298a47f4c89b0b1df34b5f733f9947fc366c3e2f2bf4db685e |
| `pr12/FROZEN.md` | faf9d7809b27b389871da937e2aed6848a3e43e80908dee04dec29dff568e64e |
