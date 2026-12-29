# Expert residency

[ExpertCacheBase](../src/HartsyInference.Core/Backends/Experts/ExpertCacheBase.cs) uses segmented LRU by default.
An attached `IRankedResidencyPolicy` receives routed accesses, completed inserts and evictions.
It ranks candidates independently of cache storage. [Offload](HETEROGENEOUS_EXECUTION.md) also uses scores for admission.

[Decayed LFU](../src/HartsyInference.Core/Moe/Residency/DecayedLfuHysteresisPolicy.cs) advances one tick per
routed access. Decay lazily from the stored epoch and add one on access. Keep the last victim unless another
score falls below it by more than `hysteresisMargin` of its score. Access or eviction clears the incumbent.
Resolve ties in candidate order for reproducibility.
