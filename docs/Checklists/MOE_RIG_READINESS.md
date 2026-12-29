# MoE rig checks

Record the tested SHA, driver, GPU model, free VRAM and resident processes. Use .NET 10,
an idle device under the GPU lock and a driver that accepts the shipped PTX.
Run the targeted tests serially from the repository root.

```bash
set -euo pipefail
dotnet test tests/HartsyInference.Core.Tests \
  --filter "(FullyQualifiedName~ExpertCacheBookkeepingTests|FullyQualifiedName~ExpertCacheBudgetTests)&Category!=Slow"
dotnet test tests/HartsyInference.LLM.Tests --filter "FullyQualifiedName~MoeExpertOffloadTests"

# On CUDA
nvidia-smi
for c in MoeFusedDecodeParityTests MoeFusedOffloadTests MoeGroupedMmaParityTests MoeGroupedOffloadTests
do
  dotnet test tests/HartsyInference.LLM.Tests \
    --filter "Category=GpuIntegration&FullyQualifiedName~$c." --logger "console;verbosity=detailed"
done
```

Check logs for each named class. Require nonzero passes, no skips and no backend guard exits.
Stop on driver mismatch or missing assets. If a failure disappears on rerun, report it as intermittent.
Run the full affected GPU category and each applicable backend separately. Use
`HARTSY_REQUIRE_REAL_WEIGHTS=1` for mandatory real-weight runs.

## Evidence

- For cache A/B comparisons, hold checkpoint, prompt, seed, device and token count fixed.
  Force eviction with a smaller budget and show it in the counters. Report hits, misses,
  evictions, bytes transferred, peak VRAM, load, prefill and decode time for both runs.
- Check outputs before comparing speed. Report hardware and measured values with logs.
  Synthetic parity leaves real-model quality, multi-node and Vulkan coverage open.
- For the DeepSeek-V4.1-Flash checkpoint see [rental prerequisites](DSV41_RENTAL_RUNBOOK.md).
