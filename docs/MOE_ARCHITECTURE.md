# Sparse expert execution

Models declare [topology](../src/HartsyInference.Core/Moe/), router math, programs and state.
Runtime uses capabilities to choose placement and caching. Backends route, dispatch, execute and combine.

## Topology

`SparseModelTopology` orders layers with sequence state and draft flag. A null MoE descriptor means dense.
For sparse layers declare these properties.

- Router — expert count, decode and prefill top-k, scoring, grouping, renormalization, scale,
  divisor and selection or token-kind biases. Exceeding `MoeRouteArgs.MaxExperts` requires host routing.
- Routed and shared groups — default descriptor and per-index overrides. Count bytes by dtype block
  geometry and split or fused gate/up layout. Shared experts run for every token.
  Set `SharedIsGated` from the checkpoint's sigmoid gate.
- Program — `down(act(clamp_gate(gate(x))) * clamp_up(up(x)))`. State activation, gate upper
  limit and up lower/upper limits independently.

## Device-resident routed stage (CUDA)

Check [MoeFeedForward](../src/HartsyInference.LLM/Transformer/MoeFeedForward.cs) and backend capabilities
for exact eligibility. Flat supported routing and compatible projection stacks can stay on device.

| Route | Layout and constraints |
|---|---|
| Indexed, ≤16 tokens | Device IDs index contiguous expert groups. Gate/up and down use Q8_1 activations, then combine slots and shared output. Replacing group members can invalidate capture. |
| Grouped, >16 tokens | Dispatch sorts token/slot pairs by expert. Read E+1 offsets once. Combine through the pair map. Check [offload](HETEROGENEOUS_EXECUTION.md) separately. |
| Host-routed | Run selected experts individually. Mapped prefetch can overlap checkpoint reads. Check `numerics.moeExpertPrefetchThreads` for network volumes. |

Grouped cuBLAS requires 16-bit results with 16-bit grouped inputs. Widen BF16 down rows to F32.
For eligible quantized stacks, grouped MMA dequantizes small tiles in shared memory with F32 accumulation.
Check the actual route before comparing results. Device and host samplers can draw different sequences
for one seed. Measure distributions separately from greedy identity.

## Capabilities

Use `SparseCapabilities.From(topology)` for shared and mixed layers, shapes, dtypes, phase-dependent top-k,
routing, clamps, draft layers and state kinds. Check draft gates and shared-expert layout against the actual
checkpoint. Auxiliary tables such as Engram require their own storage budget.

## Fingerprint

`SparseModelTopology.Fingerprint` covers geometry, routing, programs, state and draft flags. It excludes
the family label and weight contents. Validate profiles against topology and check [pack](MOE_PACK.md)
weight identity independently.

## Correctness contract

1. Match route IDs and weights exactly on identical inputs.
2. Compare per-layer results against `ExpertProgramReference` and `MoeReference` with a predefined error bound.
3. Measure logit KL and perplexity changes on a fixed corpus.
4. Require identical greedy tokens for deterministic placement, split and cache state. Adaptive moves can change rounding.

## Expert identity and sources

`ExpertKey(Layer, Expert, Bank)` distinguishes models in a shared cache. Bank 0 is the single-model default.
Account and evict by bank and layer. `IExpertSource` identifies host, mmap, pack or device backing.

## Residency queries

`LookupResident` observes resident or uploading experts. `AcquireResident` pins those and reports misses
without resolving or uploading them. `Acquire` pins all, uploading missing entries.
See [eviction](EXPERT_CACHE.md) and [open work](Checklists/ROADMAP.md).
