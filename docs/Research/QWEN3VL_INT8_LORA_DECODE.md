# Packed INT8 Qwen3-VL decode with a LoRA adjunct

Status: closed, not a defect. The repro compared two decode steps for different tokens.

## Conclusion (2026-12-15)

`Run` in the test picks each side's own argmax from its prefill logits and decodes that token. On the 3060 the prefill argmax differed: CPU 125, CUDA 434. Prefill logits agree to 1e-2, but a flipped argmax makes the decode step a different token, so the logits are uncorrelated (1.35 relative RMS, about sqrt 2 for unrelated vectors).

With one forced token on both sides (the CPU's argmax), the same all-four, all-layer case agrees: decode relRMS 1.15e-2 (preloaded and not). The test now asserts that (`Cuda_DecodeWithAdapterOnAllProjections_AgreesWithTheCpuForOneForcedToken`). The 1.35 numbers in the earlier sections below were measured with the unforced comparison; the trace and the sweep describe where the disagreement showed up, not a kernel fault. The k/v buffer and temporary-free experiments were run against that unforced comparison too and are not needed.


## What is wrong

The packed INT8 decoder (ComfyUI `int8_tensorwise`, ConvRot group 256, a scale per row) with a rank-3 LoRA adjunct on `q_proj`, `k_proj`, `v_proj` and `o_proj` of all four layers:

| Case | Prefill relRMS against the CPU | Decode relRMS against the CPU |
|---|---|---|
| No adapter | 1.12e-2 | 1.03e-2 |
| Adapter on one projection kind, all layers (q, k, v or o) | 1.18e-2 to 1.22e-2 | 1.03e-2 to 1.16e-2 |
| Adapter on two or three kinds, all layers (every subset tried) | 1.07e-2 to 1.24e-2 | 1.07e-2 to 1.24e-2 |
| Adapter on all four kinds, one layer | 1.06e-2 to 1.12e-2 | 1.03e-2 to 1.13e-2 |
| Adapter on all four kinds, three layers | 1.14e-2 | 1.18e-2 |
| **Adapter on all four kinds, four layers** | 1.03e-2 | **1.35** |

Preloading the factors makes no difference. A dense F32 adjunct agrees with the CPU at one and twelve rows (1e-7).

## Trace of the failing decode step (the k and v outputs of layer 0 share a device pointer)

Each adjunct call's output device pointer, read just before its Accumulate (`CudaBackend.LinearImpl`, traced build, not committed). Decode step, layer 0 of the all-four case:

```
out=30723592 dev=204C00800 in=25301379 w=65370760 n=256 inputN=256
out=14730773 dev=204D16800 in=25301379 w=64604114 n=64 inputN=256
out=36755520 dev=204D16800 in=25301379 w=41300193 n=64 inputN=256
out=22859295 dev=204C00800 in=34930376 w=28137373 n=256 inputN=256
out=25034386 dev=204C00800 in=20252213 w=44606316 n=256 inputN=256
out=26034861 dev=204D16800 in=20252213 w=54861376 n=64 inputN=256
out=59015315 dev=204D17000 in=20252213 w=53299218 n=64 inputN=256
out=64931457 dev=204C05000 in=6494098 w=30471863 n=256 inputN=256
```

Two calls that are both live in `ProjectQkv` (k and v) report the same device pointer. The same pointer recurs in later layers.

## Experiment: are the temporaries the cause?

Hypothesis: `LowRankAdjunctGemm.Accumulate` frees its `projected` and `delta` temporaries, the pool returns the pointer early, and the next projection's output is allocated over a live buffer. Test: keep those temporaries alive (never freed).

Result: **still red** (decode relRMS 1.349). The early free of the adjunct temporaries is not the cause. The k/v pointer sharing in the trace is not yet shown to matter: k and v together pass in the subset sweep.

## Not yet tested

- Giving the decode k and v projection outputs their own buffers in `ProjectQkv`.
- The `GenericTransformer` decode path below the projections (the decoder's own buffers and KV-cache writes).

## Other users of this route on main

- The magic prompt (`Ideogram46MagicPrompt`): refused on an INT8 encoder with its LoRA until fixed.
- Duo Intent: loads its LoRA through the same decoder; its base is BF16 as stored (`request.IntentQuant` defaults to as stored), so the INT8 route is not used by default. A GGUF Q4_K base uses the GGUF blocks and was not tested. Recorded as unverified; no Duo weights of the needed form are on E:.
