# Expert residency

[ExpertCacheBase](../src/HartsyInference.Core/Backends/Experts/ExpertCacheBase.cs) uses segmented LRU by default.
An attached `IRankedResidencyPolicy` receives routed accesses, completed inserts and evictions.
It ranks candidates independently of cache storage. [Offload](HETEROGENEOUS_EXECUTION.md) also uses scores for admission.

[Decayed LFU](../src/HartsyInference.Core/Moe/Residency/DecayedLfuHysteresisPolicy.cs) advances one tick per
routed access. Decay lazily from the stored epoch and add one on access. Keep the last victim unless another
score falls below it by more than `hysteresisMargin` of its score. Access or eviction clears the incumbent.
Resolve ties in candidate order for reproducibility.

## Idle mapped Qwen4 experts on Windows

The one-CUDA-device mapped route runs cache misses directly from the checkpoint on CPU. Under host pressure,
the engine visits recently routed CPU expert pages last during the existing idle scan. It takes a snapshot under
the cache lock after the slot drains. Each distinct key passed to `AcquireResident` updates its usage rank, including
CPU misses that never upload. The snapshot excludes experts currently cached or uploading on GPU. Rank estimates
future use from all recent routes, including past GPU hits for an expert that has since been evicted.

This changes eviction order only. It creates no host copies, page locks or speculative reads. The priority budget
is at most one mapped working window and respects both load and request expert RAM limits. The original 8 GiB
scan includes both ordinary and deferred pages. Shared pages count once, and a persistent shortage can still
evict the deferred pages. An empty history keeps file order. A busy or disposed cache skips the scan. The OS can
reclaim pages at any time. Admission uses fresh room after pending claims and gives no credit for expected exits.
