# DeepSeek-V4.1-Flash rental prerequisites

**CPU certification blocked.** This tree lacks `tests/dsv41-certification.sh`, the
`tests/python-reference/deepseek_v41` dumps and their test harness. Restore and rehearse the lane
before renting. The catalog marks the official release structural. [MoE tests](MOE_RIG_READINESS.md)
on a GPU establish kernel coverage only.

## Checkpoint

Agree on a lane, spend and time limit, transfer cost and volume retention. Allow 512 GB RAM, 1 TB
NVMe, .NET 10 SDK, git and Python 3 for the CPU oracle. Reserve 600 GB for the checkpoint and
measure each dump before proceeding. Cap oracle memory below available RAM.

Copy a pinned mirror or set `CKPT` to the destination and download. Keep any `HF_TOKEN` session-only.

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash \
  --revision dba1be0a40aa45a94ad051997016db3960a90277 --local-dir "$CKPT"
```

Check all 48 safetensors shards (510,296,708,312 bytes), their index and the 36 non-weight
files against that revision.

## Acceptance criteria for the restored lane

Compare with unmodified upstream. Keep the original fixture contract.

| Fixture | Required evidence |
|---|---|
| `DSV41_ORACLE_DIR` | `DSV41_FULL_RUN=1`, 40 structural layers, 16 teacher-forced steps from `0,671,6102,294,8760,344`. Keep layers, mode, IDs and greedy tokens in `meta.json` |
| `DSV41_DSPARK_ORACLE` | Real DSpark, prompt capped at 160 tokens |
| `DSV41_REAL_SLICES` and `HARTSY_DSV41_SHARD3_FIXTURES` | Real slices and Engram shards, with `manifest.tsv` for shard 3 |
| `DSV41_VISION_ORACLE` | Grids 28×28 and 17×23 |
| `DSV41_TOKENIZER_JSON` | Tokenizer and parser on release `tokenizer.json` |

Set `HARTSY_DSV41_FLASH_DIR` to the release and `HARTSY_REQUIRE_REAL_WEIGHTS=1`.
Run classes serially. Stop on missing inputs, skips or intermittent failures.
Save commit, verification output, logs, memory and disk readings, GPU and driver if applicable.
End the instance after the lane. Review evidence before updating [parity](PARITY_VERIFICATION.md).

CUDA expert tests require an idle SM80+ card and a driver supporting PTX 9.0 (580+).
The old positive control needed 1.6 GB free. Record native FP4 runs separately on SM100 and SM120.
GPU generation, multi-GPU, [two-node](MULTI_NODE_NCCL_PLAN.md), offload and AMD Vulkan each need independent evidence.
