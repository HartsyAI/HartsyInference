# Multi-GPU operation

Choose placement by purpose and measure on the actual topology. Engine PlacementConfig is the contract; CLI and extension settings translate into it. [Open work](Checklists/ROADMAP.md) tracks hardware/family gaps.

| Purpose | Library settings | CLI |
|---|---|---|
| Fit LM layers across cards | ShardDevices, optional ShardRatios | --device "cuda:0+cuda:1" (text), --lm-shard-gpu |
| Fit diffusion blocks | ShardDevices + EnableDitSharding | --dit-shard-gpu |
| Place text encoder or VAE | TextEncoderDevice / VaeDevice | --te-gpu / --vae-gpu |
| Run CFG branches concurrently | CfgParallelDevice | --cfg-parallel-gpu |
| Split attention context | ContextParallelDevices (primary first) | --cp-gpu |
| Serve independent requests | One InferenceEngine per ordinal | Separate processes or library routing |
| Audio on one card, LLM on another, one engine | Engine on the audio card; TextRequest.Device on every LLM request | --device (text) |

DiT sharding, CFG parallelism and context parallelism are mutually exclusive. Explicit settings take priority over ParallelPlanner suggestions (--parallel auto); inspect the logged decision. Confirm ordinal-to-physical-GPU mapping; CUDA_DEVICE_ORDER=PCI_BUS_ID makes it explicit.

## Routing requests across cards

`IInferenceEngine.MemoryEstimation` answers, without loading weights, whether a request fits this engine's card: `AssessAsync(spec, new MemoryEstimateRequest(width, height, frames, Vram: overrides))` returns `Resident`, `Streamed`, `Infeasible` or `Unknown` under the effective VRAM policy, placement and the levers the model wires. Headers are read once per checkpoint per process, so a host can ask every engine about every queued request. Capacity is total VRAM less a 2 GB reserve, not free VRAM. Families that implement `DescribeMemory` (Wan today) are sized with their pipeline's own activation formulas; the rest report `HeaderOnly` accuracy, so route on them but let the engine's pre-flight have the final word. The SwarmUI extension's fit gate is the reference consumer.

## Contracts and limits

- Layer/block sharding places contiguous ranges using available memory or explicit ratios. It pools weights, but sequential boundaries add transfers. LLM final norm/head/sampler live on the final stage; stage-local KV follows layer placement.
- Staged LM decode disables graphs/speculation. SSM/Mamba and Gemma-4 per-layer embeddings are excluded, except `qwen4exp`: its Qwen4 trunk splits layers across devices (cached decode carries each stage's own layer state in `Qwen4DecodeState`, and long prompts pipeline their passes across two stages while `numerics.qwen4StagePipeline` is on; its step graph is captured per segment and replayed across a stage boundary, while the graph-disabling rule above applies to every other staged LM), and its routed experts may additionally offload per stage through `MoeExpertOffload`.
- Most diffusion families use two stages. Qwen-Image supports N stages; three backend instances on two physical cards do not verify three physical GPUs. Sharding disables step graphs/cache/streaming; inspect family-specific fallback logs for unsupported compositions.
- CFG replicas must fit both cards with operating headroom. Exception-only preload success can still leave the secondary thrashing; an active log alone does not prove a speed benefit.
- Wan context parallelism has two-rank/no-dual-expert/no-step-cache restrictions. Qwen-Image CP exists, but the documented unequal-VRAM pair verified fallback, not active two-card execution. LLM tensor parallelism has exact-token correctness coverage; expert parallelism remains open.
- Transfers can use peer/NCCL transport or host staging depending on operation/topology. Missing NCCL has a fallback; do not extrapolate PCIe measurements to NVLink.
- An engine built on the audio card serves an LLM on another card through `TextRequest.Device`. Text slots build their own backend per device and gate only that ordinal, so the LLM loads nothing on the engine's card. A generate or stream request without `Device` lands on the engine's card. `CountTokens` takes no device and loads nothing: it uses an idle loaded slot's tokenizer or an estimate. Audio runner leases (`OpenSynthesizerAsync`/`OpenTranscriberAsync`) always use the engine's backend, and their caller gates that device (`DeviceGate.Acquire(engine.ComputeBackend)`) around each call.
- One engine per card keeps independent requests local; this is a consumer routing pattern, not an automatic API fleet scheduler. DataParallelServingEngineTests records 1.71× for four requests in the August 7 campaign; the old “skeleton only” claim was obsolete.
- Same-GPU engines serialize by default. Concurrent mode is opt-in pending soak; the historical capture-abort allocation leak was fixed. Re-run capacity/cancellation tests for changes.
- Mesh and most world-model placement remain limited; Oasis VAE overlap is implemented. Frame-paced worlds need latency validation before adding boundary transfers.
- Precision differences across SM generations require controls. Same-device split parity does not establish cross-device equality; matched-SM physical pairs still need testing.

### Qwen4 (`qwen4exp`): the context a load reserves

A Qwen4 load allocates each sequence's attention caches on the device stage that holds the layer, sized for one context. `vram.textContextTokens`
(llama.cpp's `-c`) sets that context; 0, the default, plans it from the loading request: about one token per three prompt characters, plus
`max_tokens` counted up to 32,768 (a larger limit does not size the whole load), at least 8,192. The placement charges the caches before it sizes the expert cache, so a larger setting can move experts to host
offload. A request whose prompt and `max_tokens` fit the setting runs in the reserved caches and never re-plans, grows or is refused. A
longer one gets caches of its own size when every stage has room, and is otherwise refused by name with the numbers. A follow-up turn whose
prompt starts with the last conversation (its prompt, or its prompt and reply as generated) keeps that state and prefills only the new
tokens. When the follow-up outgrows the context the state's caches were sized for, the caches grow in place to the longer context (with
the same room for later turns, or exactly the need when the stage has no room for that), keeping every held row, after the same
per-stage memory check a new context gets, and the grown caches stay allocated for the conversation's life (an explicit
`vram.textContextTokens` is then no ceiling for a held conversation); without the room the conversation is dropped and the follow-up
prefills in full. Either way
the log says so (`[Qwen4] Conversation reuse: grew ...` or `dropped ...: <reason>`), and the reason is on the request's
`[TextService] Request:` line. A conversation past the reserve is sized with room for its next turns (4,096
tokens or a quarter of the prompt) so it keeps reusing; that room is allocated with the caches and held for the conversation's life,
so a model loaded on the same card later sees it as used, and when a stage has no room for it the conversation is sized without it. A request without a `PrefixCacheKey` reuses its tenant's last conversation, so on a
server shared by callers in one tenant the time to first token shows whether another caller's conversation began with the same tokens (no
content is shared); `vram.textPrefixReuse=false` turns reuse off. The load log prints one line with the context, each stage's reserve in MB, and what a longer request
does. Set it with `hartsy settings set vram.textContextTokens 32768`, for one run with `--set vram.textContextTokens=32768`, through the API
with `PUT /settings/engine/vram.textContextTokens` (`{"value": "32768"}`), or in SwarmUI through the engine settings file or `KnobStore.Set`
from the extension. The setting is `Construction`: restart, or load the model again, to apply it.

Cost per full-attention layer (10 of the 40 trunk layers on Qwen4-35B-A3B; the Gated DeltaNet layers keep a fixed state):

- K and V: 2 KV heads × 256 head dim × 2 × F32 = 4,096 B per token.
- Device indexer keys: a 128-wide raw key per token plus a pooled key per 4-token group, F32 = 640 B per token.
- Waiting hidden rows: at most 2,051 rows × 2,048 × F32 = 16 MiB, fixed.

| context | K/V | indexer | waiting rows | all 10 layers |
|---|---|---|---|---|
| 32,768 | 1,280 MiB | 200 MiB | 160 MiB | 1,640 MiB |
| 65,536 | 2,560 MiB | 400 MiB | 160 MiB | 3,120 MiB |
| 131,072 | 5,120 MiB | 800 MiB | 160 MiB | 6,080 MiB |

On a 24 GB + 12 GB split, each card holds the share of its own attention layers. With the 10 attention layers split 6 and 4, the 24 GB card
holds 984 / 1,872 / 3,648 MiB at 32k / 64k / 128k and the 12 GB card holds 656 / 1,248 / 2,432 MiB. The expert cache gets what is left, so
check the load log's per-stage line, then the placement line, before a long-context run.

YuE/CosyVoice use shared LM placement. The historical audio-LM policy chooses Q4_K for single-card fit and unquantized weights when sharded; inspect the resolved family policy and settings before comparing quality. Current settings and defaults are declared by EngineKnobs; see [Settings](SETTINGS.md).

Extension settings historically include GPU_ID, TextEncoderGpuId, VaeGpuId, DitShardGpuId, LmShardGpuId and CfgParallelGpuId. Verify the extension's pinned version for its current surface; do not infer deployment state from this repository.

## Recorded evidence

These are retained August 2026 measurements, not fresh runs. The previously linked local results/2026-08-05_multigpu_speeds.md is absent from the tracked repository. Preserve the numbers with this limitation; re-run tests/run-multigpu-campaign.sh with its required checkpoints for current evidence.

Highlights (RTX 4090 + RTX 3060, PCIe, no P2P — every hand-off host-staged):

- **Qwen3-32B Q4_K_M**: cannot load on the 4090 alone (OOM at 0.3% free) → **runs at 11.8 tok/s** split 16.7 + 10.2 GB (committed regression test).
- **Qwen-Image 20B fp8**: 13.4 + 6.2 GB pooled. Fidelity gates (2026-08-06): same-device split SSIM **1.0000** (> 0.99 gated), cross-device with matched fp8 regime (`numerics.fp8Native=false`) **0.9929** (> 0.95 gated); the default cross-device SSIM (~0.18) is **informational only** — a per-tensor-fp8 outlier-channel regime difference between SM 8.9/8.6, root-caused as NOT a sharding defect (`QwenImageFp8PrecisionDiagnosticTests`; the previously-recorded 0.9734 was contradicted and withdrawn).
- **MiniMax-H3 fp8**: cross-device sharded mosaic root-caused (scale-blind fp8 fallback dequant in `LinearImpl`) and **fixed** — cross-device SSIM 0.17 → **0.9597** at defaults, a real > 0.90 gate again; same-device 1.0000 throughout; pooling +13,998/+10,086 MiB at no wall-time cost in that run (cross-device sharded 30.7 s vs unsharded 30.8 s warm).
- **Chroma HD**: sharded run was *faster* than baseline (49.8 → 39.0 s) — the baseline paid other costs.
- **Wan TI2V-5B** TE placement: **43.7 → 32.7 s**. LTX-1 TE+VAE: **16.4 → 10.2 s**.
- **Wan context parallelism**: mechanism byte-exact; real cross-device SSIM 0.9616 (> 0.90 gated; whole-model cross-arch ceiling 0.7774 measured as the control); slower at tiny geometry (35.7 vs 22.4 s) — the win case is long sequences on balanced links.
- **Collectives**: AllReduce bit-exact cross-device; AllGather **4.79 GB/s** host-staged/SHM on this no-P2P box.
- **Oasis** `VaeDevice` overlap: 5.20 → **3.85 s** warm, SSIM 0.9999, both GPUs concurrently busy.
- **YuE Stage-1 bf16**: 8.7 + 4.3 GB pooled (vs 13.5 GB + activations on one card, or Q4_K crushing); full pipeline sings supplied lyrics near-verbatim per Whisper STT at both precisions.
- **VLM split**: mllama + Qwen2.5-VL exact text parity sharded vs unsharded; mllama per-token decode slower (10.6 vs 14.8 tok/s, no-P2P vision-state copies).
- **SDXL CFG-parallel**: correct (SSIM 0.9984) but 2.6× slower denoise on this box — the F32-staged ~10 GB UNet replica strangles the 12 GB card.
- **Same-device split bit-exactness**: Flux same-device DiT split is bit-exact over 262k output values; Llama-3.2-1B layer split has exact token parity. Cross-device runs are SSIM/tolerance-gated instead only because mismatched SMs (8.6 vs 8.9) legitimately take different fp8/GEMM paths.


Large Wan CP geometry (832×480×25 frames) also lost: 4m09s versus 1m12s single-card. Longer sequences alone therefore do not establish a win on the heterogeneous no-P2P pair. Qwen matched-regime testing remains necessary; never dismiss cross-device corruption as hardware drift without a control.
