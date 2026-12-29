# Troubleshooting

Search for the symptom, model, operation or error. Use the relevant section only.

- **Wrong output** — [compare to upstream](#parity-debugging-methodology), [token IDs](#tokenizer--text-encoder-gotchas),
  [attention](#attention--rope--multi-head-parity), [weights](#weight-layout--transpose--converter-parity),
  [quantization](#quant--fp8--w8a8-numerical-findings), [VAE](#vae--latent-scaling--encoder-parity), [sampling](#scheduler--flow-match--sampling).
- **Crash, hang or slowdown** — [CUDA lifetime](#gpu-memory--caching--lifetime-cuda), [residency](#gpu-residency--throughput-cuda),
  [PTX](#cuda--ptx-kernel-pitfalls--toolchain), [profiling](#profiling-pitfalls), [Vulkan](#vulkan-spir-v--glsl-pitfalls),
  [serving](#serving--production).
- **Model-specific checks** — [LLM](#llm--gguf-loading-gotchas), [audio](#tts--stt-lessons),
  [video](#video-specific-bugs), [3D](#3d--mesh-bugs), [vision](#vision--detection-porting-traps).

## Parity-debugging methodology

1. Pin both revisions, weight hashes, tokenizer, settings and dtype. Record the backend and actual kernel route.
   Start with the real upstream model. An independent port can repeat the same mistaken assumption.
2. Replay the same noise, token IDs, conditioning and time grid. Matching seeds across RNGs rarely
   guarantees the same samples. Swap in one upstream boundary tensor at a time to isolate the failing stage.
3. Find the first mismatch. Check shape, dtype, min/max, mean, standard deviation and non-finite counts.
   Bisect layers, then compare inputs, norms, Q/K/V, rotated heads, attention, MLP and residuals. For
   autoregressive drift, feed the same prefix and compare logits before the first differing token.
4. Estimate numerical noise by running upstream at both precisions. Rough F32 diagnostic error scales
   are `1e-7` elementwise, `1e-6` norms, `1e-5` linear, `1e-4` attention and `1e-3` for a full forward.
   Keep the actual [acceptance tests and evidence](PARITY_VERIFICATION.md) separate. For historical
   causes see [diagnostics](Parity/Diagnostics.md).
5. At the first divergence inspect layout, scale, stride, aliasing and dispatch. NaNs suggest overflow
   or invalid operations. Finite garbage can come from misinterpreted bytes. Repeat on CPU and the
   target accelerator, including cold and warm runs.

**Sharp image ignores text.** Change only the prompt. Compare the change between A and B at each
stage against upstream's change. Try zero conditioning, then valid rows, padding and register tokens
separately. Repeat across seeds and CFG. Two distinct networks can yield a nonzero CFG difference
even with broken text injection.

**Drift starts at time embedding.** One F32 ulp in a frequency can move the phase by `6e-5`.
Replay the exact sinusoid before debugging downstream layers. See `dump_flux2_edit_tiny.py --stages`.

## Tokenizer & text-encoder gotchas

- Diff the rendered chat template, token IDs, added tokens, mask, position IDs and selected hidden
  layers before comparing attention. Check CLIP's BPE regex, `</w>`, EOS and padding. For SD3 check
  the 768-dimensional CLIP projection. Z-Image reads a raw penultimate layer.
- **Prompt ignored despite matching taps.** Ideogram 4 uses hidden-major `hidden*K + tap`.
  A tap-major `tap*H + hidden` concatenation silently permutes projection columns. Test with multiple taps.
- **Only padding differs.** Match upstream's encoder call. If it slices `embeds[mask]`, drop padding.
  If the DiT consumes it, compare real and padding rows separately. Flux2 Klein and Iris-Z use
  `TextEncoderPadding.SequentialPositions` (`0..L-1`). Qwen3-VL's rotary index uses
  `MaskDerivedPositions` (`cumsum(mask)-1`, pads set to 1). Open Vision Banana's real tokens
  matched within `3e-3` under the wrong policy while normal directions moved by 22°.
  Compare upstream F32 and BF16 with `dump_ovb_reference.py --inputs-from` to isolate rounding.
- **Sliding-window STT mismatch.** Supply the reference Moonshine encoder's `attention_mask`.

## Attention / RoPE / multi-head parity

- Verify query and KV head counts separately. In GQA, query head `h` reads KV head
  `h / (hq/hkv)` with integer division. Confirm the declared head count versus width,
  QKV split order, rotary fraction, index offsets, frequency base and cache advancement.
- Check split-half versus adjacent-pair rotation and the attention scale. Zonos uses interleaved
  pairs and `1/√head_dim`, Dia split halves and 1.0. Either a prefix layout error or a missing
  `cache.AdvanceLength()` can give instant EOS. For YaRN reproduce the dimension-index ramp and
  `attention_factor` (Lens 1.3466×).
- **Black output only in F16.** Inspect V even if Q and K have norms. Lens reached 71,583,
  above 65,504. MiniMax-H3 DiT residuals reached ~2.7 million. Keep wide-range attention on those
  paths, including PV storage in quantized attention. The H3 video VAE is separate.
- **Washed-out Ideogram 4, all finite.** If the projection before RMSNorm applies a positive damp
  `c`, the norm needs `c²·eps`. Check `F16SandwichDamp.NormEps` and whether the selected product
  route actually applies the damp. Compare with `numerics.ditF16=false`.
- **LongCat-Image turns non-finite late.** The released BF16 weights at 1024² on a 3060 failed
  at σ ≤ 0.85 in the F16 loop, stayed finite at 0.9–1.0 and worked in F32. The cause remains
  unisolated. Inspect AdaLN-Zero modulation, gates and residual scales with debug logging before
  changing `AllowF16Loop`.

## Weight layout / transpose / converter parity

- Torch linear stores `[out,in]` for `x @ W.T`. GGUF reverses shape metadata. For ordinary
  `nn.Linear` relabel the shape without moving the bytes. Raw parameters such as
  `mm.input_projection` can require a transpose. Compare actual values on a non-square tensor.
- Inspect the converter's mapping for fused projections, biases, patch flattening, LoRA down/up/mid
  order and SigLIP mmproj FFN names. Check Lens MXFP4's `transpose(1,2)`. Verify one whole converted
  layer against the original, including quant scales and downstream column order.

## Mixed-dtype checkpoints & dtype-sensitive kernels (recurring)

- Inspect each tensor's dtype in the header. A `float*` read of BF16 norm scales produced a regular
  16-pixel grid on Z-Image Base while Turbo's F32 scales worked. Cast once at load where F32 is required.
- Match storage width on inputs, output allocation, PTX loads and stores, temporary buffers and
  epilogues. Verify cuBLASLt bias dtype against the selected output. Audit F32 norms and bias
  separately from FP8 weights. Track `Fp8ScaleFactor` through views and conversions.

## Quant / FP8 / W8A8 numerical findings

**Wrong magnitude from the first linear.** Inspect companion names, shapes and values before loading.

| File or symptom | Check |
| --- | --- |
| ComfyUI `fp8_scaled` | Raw E4M3 up to ±448, scalar `.scale_weight` and `.scale_input`, zero-byte marker. Plain Dev FP8 can already be scaled. Z-Image uses `.weight_scale` and `.comfy_quant`. |
| ModelOpt Qwen3-8B | `ApplyFp8ScaledDequant` folds scalar `weight_scale` or `scale_weight` into `Tensor.Fp8ScaleFactor`. Keep `input_scale` or `scale_input` for activations. `k_scale` and `v_scale` are KV-cache scales. |
| Unsupported FP8 layouts | A grid of `weight_scale_inv` values for 128×128 blocks or a per-channel vector needs its own decoder. Check for leftover scale tensors on each loader path, especially outside `TextEncoderQuantNormalizer`. |
| Suspiciously high aggregate Qwen3-8B error | Row 0 RMS was ~355 versus 1–5 elsewhere. Measure by row and check `model.layers.6.mlp.{gate,up,down}_proj` precision. Keeping those BF16 cut row 0 error by about an order of magnitude. |

**Same files work on a 3060 and fail on a 4090.** Compare `--set numerics.fp8Native=false`.
Native FP8 GEMM rounds activations to E4M3. On OVB 4B the bicycle mask fell from 21,825 pixels to zero.
`Fp8ActivationRoundingMeasurementTests` measured ~42% feature error across padded rows and real
rows combined. Per-row scaling still gave ~38%. Check `TextEncoderTensorHelpers.KeepOffNativeFp8Gemm`
on new text encoder weights. A cast or requantization creates new weights. Measure the DiT separately
([multi-GPU notes](../MULTI_GPU.md)).

**Faster kernel, worse end result.** Test actual activations and final output. W8A8 local errors were
3–5× larger on real data. SmoothQuant cut local error 29% while SSIM fell from 0.9210 to 0.9144,
below the 0.95 gate. cuBLASLt 13.1 accepted plain column-major INT8 TN layouts. Q6_K GEMV gained
6.4% by issuing loads before unpack and FMA. Shared-memory input staging regressed 11% in another
trial. Measure the target shape and backend.

## Gated activations (GEGLU / SwiGLU / GLU)

Split the last axis for each row of `[outer,2D]`. Output element `i` uses input offset
`(i/D)*2D + i%D` with integer division and its partner `+D`. Verify the activated half,
GELU approximation and gate order. A `[2,2,2D]` test catches a whole-buffer split.

## Norm-layer architecture quirks

- **Gemma 2** has pre/post attention and pre/post FFN norms, GeluTanh and RMSNorm scale `1+weight`.
  `post_attention_layernorm` is the attention output norm.
- **Z-Image** ends with non-affine LayerNorm `eps=1e-6` and `norm(x)*(1+scale)`.
- **CLIP** conditioning std near 5 instead of 1 suggests a missing `final_layer_norm`.
- **HiFiGAN** NaN on long inputs can be cancellation in `E[x²]−E[x]²`. Try two-pass double
  variance in `AdaInstanceNorm1d`.

## VAE / latent scaling & encoder parity

- **Speckles on flat edits.** Compare encoded latents against upstream. A higher correlation after
  a (+1,+1) shift suggests wrong pixel parity. Check stride-2 right/bottom zero padding then
  convolution with padding 0. Symmetric padding gives the same shape and a round trip may still work.
- **LTX lattice or blotches.** Apply each channel's `raw = latent*std + mean` from
  `per_channel_statistics` before decode. For all-zero attention verify `[B,1,seq,C]` input to SDPA.
- **OOM at decode.** im2col alone can take several GB at 1024². Check whether denoiser weights can be
  released after synchronization, before VAE allocation. Keep tensors needed by later stages.

## Scheduler / flow-match / sampling

- For static or blown-out samples compare the reference's sigma direction, prediction sign,
  `t` versus `1−sigma`, input scaling and residual gate activation. For Euler epsilon prediction
  the derivative is the model output, which avoids dividing by zero at the last sigma.
- Match the time embedding layout. SD1.5 uses `[cos,sin]`. Verify the frequency divisor, time multiplier
  and base in the model's own implementation.
- For diffusers dynamic shift with explicit `linspace(1,1/N,N)`, use
  `FlowMatchEulerDiscreteScheduler.FromMu` with double µ. Cast the grid to F32 first and compute
  `e/(e+(1/t-1))` with `e=float32(exp(mu))`. Algebraic rearrangement moved values by up to
  32 ulp. Without explicit sigmas, check the `sigma_max` to `sigma_min` grid. See `FlowMatchSigmaParityTests`.
- Test unequal padded and valid caption lengths. Verify caption/image concatenation, position offsets,
  pad IDs and output slicing. Validate any step reuse on the model's own schedule and task metric.
  For video include temporal quality.

## GPU memory / caching / lifetime (CUDA)

| Symptom | Reproduce or inspect |
| --- | --- |
| Same grey image for every seed | `FreeActivations` discards unpinned device results. Pin or `OffloadActivation` live results before the sweep. |
| `ObjectDisposedException` at aligned sizes | Padding and reshape helpers may return the input or share storage. Check ownership and identity before disposing either tensor. |
| Parallel-only native corruption | A raw `DataPointer` or span can outlive its tensor. Force collection and finalizers between write and read in an isolated repro. Keep the owner alive with `using` or `GC.KeepAlive` after the last pointer access. |
| Late double free | Trace addresses and streams. Keep allocation and `cuMemFreeAsync` ordered through the pool, including caches and retries. |
| Error 700 on the second generation | Check graph replay after eviction or reload. Reset graphs before releasing captured weights or fixed buffers. Diagnose the first failure before cleanup errors. |
| `FREE of external device ptr` outside capture | Find the earlier failure that skipped capture end or `StepGraphReset`. Exercise failure paths, disposal and repeated generation. |
| `ResidencyLockCycleException` | Two backends may be reading each other's tensors while holding separate cache locks. Sync shared tensors before splitting work or give each branch its own inputs. |
| Concurrent collection error in `GpuResidencyCache` | Trace release, host reads, sweeps and backend disposal. Hold `DeviceGate` across the sweep after service and audio locks. Check `ResidencyLock` and pending reset. |

**Graph capture fails intermittently.** `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` (901) can pair
with `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT` (906) on a different thread using legacy stream 0 in
the same context. Compare isolated versus concurrent engines. Look for a raw synchronous driver
copy or a context-wide sync. Check eager fallback and `StepGraphFailureBudget`. For repeatable
failures isolate the first illegal op, including promotion on a cold run. A warmed backend can hide it.

## GPU residency / throughput (CUDA)

1. Time complete stages, compare cold and warm runs and divide synchronized loop wall time by steps.
   Resident OVB 4B logged 2.4 s on a short run versus ~4.8 s steady. Why the early readings differ
   remains open. Record hardware, placement, memory before and after each preload and the selected paths.
2. With low GPU utilization, check `GetD2hSyncCount()` and `nvidia-smi dmon -s u`. A `DataPointer`
   or `AsSpan` read can drain the stream. Audit CFG, gating, norms, RoPE, slices, FFT, routing and host
   allocation. Ideogram 4 once made ~370 syncs per forward. Count unavoidable final reads separately.
3. If launch counts dominate, inspect `Concat` on a non-leading axis. A per-slice copy put ~280k nodes
   in a Hunyuan3D graph. Also check transposed convolutions, projections over unused prompt positions
   and recurrent loops. For a preview, use the backend unpatchify operation. A graph-only buffer
   can be absent during eager execution.
4. For cancellation latency, time `Sync()` after cancellation in a controlled test. The host stops
   submitting but the device still drains queued work. Check `DeviceRunAhead` before shortening
   the cancellation polling interval.

**Streamed model slows as RAM fills.** GPU headroom and host headroom are separate. Log available RAM,
commit, working set, disk reads and pinned-copy speed. OVB 9B with 6 of 32 blocks resident on a
12 GB card used ~36.5 GB host commit and ~35.5 GB working set. Throughput fell from 8.6 to ~2 GB/s.
Look for `[VRAM] FLUX.2 reference edit`. Mapped weights can also compete with the file cache.

**Windows TRELLIS.2 or Pixal3D stalls.** An allocation can succeed while the driver pages live
buffers. Check reported free VRAM after preload, `vram.preloadHeadroomMb` and
`vram.overcommitReliefMb`. Verify grouped preloads separately. Trim free pool storage only outside
capture. For shape or texture flows, `StageWatchdog` compares progress with prior completed steps
(~10× median). It can warn about a call that never returns and fail after a stalled step returns.
It cannot interrupt a running backend call. The first step can include uploads and setup.

**Greedy graph and eager text differ.** On a 4090, Qwen3-4B Q4_K_M, 8192 prompt tokens,
128 generated and seed 42 diverged at character 343 on both [PR 12 benchmark pins](../../benchmarks/attention/reports/pr12-qwen-primary.md).
The graph result repeated across 40 runs. Capture token IDs and logits at the first differing step
to distinguish a near-tie from stale replay. The original run saved text only.

## CUDA / PTX kernel pitfalls & toolchain

- **Error 218 or invalid handle.** Compare device SM to the loaded `.target` header.
  `CudaKernels.PtxPath` selects compatible modules. Check `[Cuda] SM x.y PTX variants` and
  skipped-module logs. An sm_80 module cannot run on sm_75.
- **Error 222, unsupported `.version`.** Check the emitted ISA and driver together. A newer
  NVVM produced PTX 9.3 for drivers accepting 9.0. Use the [pinned rebuild](../../src/HartsyInference.Cuda/Kernels/README.md).
  nvcc and NVRTC can stamp identical version headers on different output. Verify the frontend,
  includes and staged artifact that the process actually loaded.
- **Illegal address only at larger shapes.** Use 64-bit arithmetic before multiplying dimensions
  in both host and device code. `512×3×3×1024²` exceeds uint32. Check padded CausalConv3d
  allocation and indexing (`hp=h+2*padH` and the corresponding width), rank-2 operands,
  `LinearTransB` output bounds and LSTM scratch sized for `max(inputDim,hiddenDim)`.
- **Only some resolutions fail.** UNet 3×3 stride-2 pad-1 downsampling gives `ceil(n/2)`.
  With 45 rows the skip requires 45 after upsampling from 23. Use the skip size directly.

## Profiling pitfalls

Match the device by UUID. Record `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` because logical
ordinals can change. Keep an unprofiled wall-clock control. Check graph replay coverage in Nsight
Systems and uninstrumented host operations before attributing a gap to kernel speed. Nsight Compute
estimates are upper bounds. `ERR_NVGPUCTRPERM` means the driver restricts performance counters.

## Vulkan (SPIR-V / GLSL) pitfalls

Check the [Vulkan evidence](VULKAN_STATUS.md) for the model and precision before generalizing
from a completed run.

### Dtype & output-buffer selection

- Choose the store from the allocated result dtype, including cooperative-matrix paths.
  Carry `Tensor.Fp8ScaleFactor` into GEMM alpha even after widening to F16 or BF16.
  With nonzero beta, C must be readable. Size GGUF buffers with `DType.ComputeByteCount`.
- For a black or noisy image, test `numerics.ditF16=false` and disabling step graphs
  (`numerics.ditGraphDefaultOn=false` where applicable) separately. A failed capture followed
  by eager fallback can coexist with an independent precision error.

### Subgroups, reductions & index math

- Stride over all partial sums when `gl_NumSubgroups > subgroupSize`. A 256-thread group with
  subgroup size 4 needs space for 64 partials. Exercise small subgroups and tail workgroups
  with fewer active lanes than a subgroup. Keep all required lanes through barriers.
- Audit 64-bit counts before casting to `int` for spans. For GEGLU split the last axis per row.
  For INT8 `dotPacked4x8` select signed operands when the bytes represent signed values.

### Memory, synchronization & buffer lifetime

- Flush at op boundaries. Tag deferred frees for the next timeline value (`_value + 1` while
  recording). Track cache-miss upload buffers until completion. Check whether reserved bytes
  stabilize over repeated iterations before calling it a leak.
- Verify barriers and sync2 flags. `UniformRead=0x08`, `ShaderSampledRead=0x100000000`,
  `ShaderStorageRead=0x200000000` and `ShaderStorageWrite=0x400000000`.
  Align flush and invalidate ranges down at the start and up at the end to `nonCoherentAtomSize`,
  respecting allocation bounds.
- **Repeated tokens or stale positions.** A prior dispatch can still be recorded when a host
  write overwrites its mapped control buffer. Try `Sync()` before the write. Distinguish host
  coherency from command completion. Check decode token, position and history buffers separately.

### Missing `VulkanBackend` overrides — the recurring bug class

- Confirm the call actually reaches a Vulkan override for that shape and dtype. Trace `SliceLastDim`,
  `ApplyRope`, `CopyTo`, grouped `ConvTranspose1d` and VAE operations if the GPU sits idle.
  A default host implementation can be correct and incur a sync every layer.
- Exercise `KvCacheAppendDev` and `FlashAttentionDev` with a deliberately stale host offset.
  Verify the shader reads the device position and length fields rather than capture placeholders.
- For attention OOM inspect the selected route. A materialized score tensor grows as
  `[batch,heads,queries,keys]`. Verify online softmax coverage for the actual head size,
  mask, causal window and GQA ratio. Test partial tiles and unequal Q/K lengths.

### Shader toolchain & `build.sh`

Check the shader build list, all compile-time variants, output SPIR-V and runtime name together.
Older glslang packages rejected `-O` or `GL_EXT_integer_dot_product`. Check the compiler version
before changing the target environment. In `snake.comp.glsl` keep descriptor indices consistent
when `USE_BETA` removes binding 2. `flat` is a reserved GLSL word.

### Driver & device quirks

Confirm device identity and enabled features. A Vulkan ordinal can differ from the CUDA ordinal.
On a Windows display adapter, `ErrorDeviceLost` during long attention submissions may involve a
timeout. Start with the smallest failing shape and increase one dimension at a time. Also check
bounds and synchronization. See the [block-sparse runs](../../benchmarks/attention/reports/block-sparse-3060.md#device-losses-in-earlier-runs).

### Numerics

Check the GELU approximation. For an erf-based reference, the Abramowitz & Stegun 7.1.26
approximation has ~`1.5e-7` maximum error. Include signs, tails and mixed-precision stores.

### Testing & profiling

Use `HARTSYINFERENCE_VK_PROFILE=1` for scoped host timings and compare their sum to synchronized
wall time. Unscoped dispatches can be invisible. Run targeted tests on actual hardware. A software
ICD such as llvmpipe helps expose subgroup assumptions (size 8 observed) but can take hours on
video workloads and gives no hardware throughput evidence.

### Correctness & verification discipline

Inspect output as well as finiteness. Repeat the full real-weight run after each fixed fallback.
Check exit code, TRX, `Test Run Aborted` and discovery counts for the same filter and a single target
framework. An aborted test host can print `Passed!` with only a fraction of cases run. Some theories
expand into several cases at execution.

**Intermittent Windows testhost crash.** On RTX 3060 driver 610.88, repeated cold cooperative-matrix
pipeline compilation and teardown could end the process in `nvoglv64.dll` (Application event 1026,
`c0000005`). Another live Vulkan instance can hide it. Run the repro in its own process.

```sh
dotnet test tests/HartsyInference.LLM.Tests -f net10.0 --filter FullyQualifiedName~VulkanBackendTeardownTests
```

`VulkanInstance.HoldsProcessInstance` keeps an instance alive. In the recorded 40-round test,
`diagnostics.vkKeepInstance` off crashed 10/18 processes versus 0/13 on. Load affected reproduction.
The driver internals and other platforms remain unconfirmed. `--blame` names a running test that
may be unrelated. For a dump with a GPU context, `DOTNET_DbgEnableMiniDump=1` and
`DOTNET_DbgMiniDumpType=1` worked where type 2 failed but lacked some managed frames. Compare cold versus warm cache in isolated processes.

### GEMM acceleration: what was tried, and what holds

Measure which kernel runs on real prompts. The aligned coopmat1 path needed M, N and K divisible
by 16. At 4096 image + 13 text tokens only 16/2112 GEMMs used it. Prefer bounded loads and stores
within a dispatch, or supported NV cooperative matrix 2 clamping. A scratch pad and trailing copy
passed short tests before device loss on a longer run. Check explicit memory dependencies across
submissions and benchmark the full pipeline.

## LLM / GGUF loading gotchas

- **Only one quant produces nonsense.** Compare dequantized real tensors against a higher-precision
  copy of the same model. In prior GGUF checks, correlations near 0.2 exposed scale ordering or sign
  errors versus ~0.95–0.99 under quantization alone. A host decoder and GPU kernel can share a bug.
  Also check [weight layout](#weight-layout--transpose--converter-parity).
- **Mamba or RWKV drift.** GGUF Mamba `ssm_a` already contains `−exp(A_log)`. For RWKV-6 check
  whether layer-output weights were pre-divided and the residual needs halving every six layers.
- **Qwen3.5 paragraph boundaries differ.** Check `tokenizer.ggml.pre=qwen35`, NFC and
  `GgufTokenizer.Qwen35PreTokenRegex`. A double newline after a full stop became two 198s
  instead of 271 under the wrong split. Include combining marks in tests. See
  `SenseNovaLoopRealTokenizerTests` and `GgufTokenizerCorpusTests`.
- **Fluent but unrelated Qwen3.5 answers.** Check `q *= 1/√head_dim` before Gated DeltaNet recurrence.
  With more value than key heads, some converters tile rather than group value heads. The SenseNova
  fork at `24ea7bb` permutes QKV's V rows, z/a/b, `A_log`, `dt_bias`, convolution V channels and
  `out_proj` columns. Check `Qwen35Model.PrepareSenseNovaWeights`. Verify other exports against HF
  before choosing an order from the architecture name.
- **HDD conversion at a few MB/s.** Compare file-order sequential reads with mapped page faults.
  Linux `ShardSetOptions.AdviseRandom` disables readahead. Keep it for sparse access. For full
  conversion inspect `HfQuantWeightCache`, `ShardedSafeTensorSet.ReadCopy` and `ReadOwnedCopy`.
  File-order processing and 16 MiB positional reads improved a [Duo run](../Research/DUO_V1_WEIGHTS.md#runtime-traps).
  For large MoE models check expert views for accidental full copies and host memory pressure.

## TTS / STT lessons

### Bad speech or missing transcript

- **Generation loops or goes silent.** Match weight hashes first. Dia-1.6B and Dia-1.6B-0626
  shared all 343 key shapes. Even on the 0626 weights, the three-sentence fox prompt hit no EOS
  by step 1000 on CPU seed 0 while the 3060 reached EOS at step 1030. Compare equal budgets and
  multiple seeds. Listen and use Whisper `medium.en` for English intelligibility checks. A
  `base.en` transcript alone has been misleading.
- **Whisper runs to max length with empty output.** Read IDs from the checkpoint, keep vocabulary
  size equal to embedding rows and stop at the file's EOT. The English-only 51,864-entry vocabulary
  uses EOT 50256 and starts with SOT 50257 plus `<|notimestamps|>` 50362, without language/task IDs.
  Check `<|nocaptions|>` for no speech.
- **Kokoro gets the words right but sounds flat.** Diff duration, F0 and noise against `KModel`.
  The pitch branch needs the length-regulated DurationEncoder result, which has the same 640
  channels as the wrong style-augmented PLBERT features. Compare `EnglishG2P` with misaki,
  especially unstressed words, flap `T` and `ᵊ`.
- **Wrong accent or punctuation.** Check voice prefix and language in `KokoroFrontend`. Compare
  espeak in full clauses with the intended en or en-us voice. For Piper inspect `EspeakClauseReader`
  handling of abbreviations, dashes, ellipses and marks. Split NFD code points to keep combining marks.
- **Reference boundaries differ.** `PydubSilence` matches integer-truncated 16-bit RMS,
  whole milliseconds rounded half to even and resampled 11.025 kHz silence. At 24 kHz
  200 ms of generated silence gave 4,798 samples.
- **Short clones misread text.** Teacher-force the LM on upstream conditioning, then on the engine's.
  Compare the same 16 kHz samples before checking S3 tokens, trim, partial windows and exact
  `n_fft`. Rounding FFT size changes the spectrogram. For CosyVoice 2 and Chatterbox use the same
  noise and verify the cosine time grid. A uniform grid clipped short clips while long ones transcribed.
- **CosyVoice 2 replays the reference.** Trim prompt mel frames. Check separate Qwen text and speech
  embeddings, `llm_decoder` and `llm_embedding`, F32 autoregression and the unfused CAM++ weights
  in `s3gen.safetensors`. For Fish-Speech verify pre-norm slow hidden features. For F5-TTS inspect
  filler-tail masking, ×1000 time scale, erf-GELU stem and tanh-GELU FFN.

### Audio latency and lifetime

- Time queue wait separately from synthesis, recurrent launches, resampling and host DSP. Check
  per-timestep syncs and unbatched GEMVs before changing kernels. Use `CpuParallel` for host work
  and keep numerical partitions independent of thread count.
- **New text slow, repeat fast.** Inspect `CudaBackend.CudnnConvPlanStats`. On a 3060 new lengths
  paid ~39 heuristic queries (60–80 ms). `numerics.audioConvLengthBuckets=false` restores
  per-length selection for comparison. Verify equal output across different request orders.
- **Only slow after switching models.** Look for `[Audio] Switching`, eviction and retry logs.
  Compare free VRAM to resident bytes, `vram.autopromoteHeadroomMb` and
  `vram.audioEvictFreeVramFloorMb`. Failed promotion can cause repeated uploads without an OOM.
- **Runner lease disposed.** Reopen after `FreeMemory`, `SetBackend` or `SetPlacement`.
  Open outside `DeviceGate` because opening takes the gate. Hold it around each call.

## Video-specific bugs

- **OOM near the stage boundary.** Match the refused size to the KV cache, retained denoiser,
  decoder and scratch. Inspect `[VRAM] .../denoise plan`. The 864×480×81 MovieRoll F32 cache
  alone takes 13.5 GiB. Check `vram.movieRollKv` and the planned resident prefix before tuning
  decode chunking. For Duo compare both peaks in `DuoMemoryPlan`.
- **Duo on a full host.** Compare cgroup `memory.max`, direct and kswapd reclaim, `MemFree`,
  `Cached`, `RssFile`, shard residency and refaults against disk reads. On J6 direct reclaim
  was zero while nearly every disk read refaulted. Check the [recorded conditions](../Research/DUO_V1_WEIGHTS.md#runtime-traps)
  before attributing a different run to its cap.
- **LTX-2** uses split-half RoPE on the 22B config. Check the token axis of rank-3 captions.
  For LTX-2.5 inspect `LtxVideo2Recipe`'s decoder selection log. It tracks convolutional and
  diffusion decoder keys separately. With both present the convolutional path is standard.
  Set `numerics.ltx2DiffusionVae=true` to select the diffusion weights and confirm the decoder
  tensor count. Pin chunk budget for timing comparisons.
- **MovieRoll reference drift.** Replay rolling and context noise from one generator in draw order
  (`TorchCompatibleNoise.Stream`). Compare each teacher-forced window and Euler update, then report
  free rollout separately. Velocity error grew ~6× per step in a recorded comparison. For the
  non-Hopper reference see `tests/python-reference/movieroll_reference/fa_shim`. Use rank-4 SDPA
  with chunked queries. On Windows watch commit when mapping the 33 GB F32 file copy-on-write.
- **FastFrames slows every frame.** Check `vram.frameCacheOffload`, `IHostRowTransfer` and
  `FastFramesPipeline.PlanOffloadHost`. Compare transferred rows to changed rows and leave RAM
  for streamed blocks. Re-reading 14 GB per forward from disk overwhelmed one run. A separate
  ~40 ms cost per new attention prefix came from cuDNN finalize. Check `KvPrefix.NextTokens`
  and `IBackend.PrepareAttention`. Compare `prefix-attention --ahead 150` with no lookahead.
- **Backend fallback loops or ignores overrides.** Inspect accidental `new` method hiding and
  calls through `((IBackend)this)` that redispatch to the same implementation. Exercise teardown
  and a second job. For SwarmUI-only failures verify the deployed extension version first.

## 3D / mesh bugs

- TRELLIS `SparseDownsample` follows mean scatter reduction with zero self included.
  Divide by `count+1`. Check the real model if a second port agrees with a failing result.
- TripoSR uses DINO positional interpolation with `+0.1`. Compare reshape cache identity.
  Look for a host loop over the 256³ grid if triplane density decode dominates.
- Hunyuan3D uses `max_period=time_factor=1000`. For stalls or huge graphs see [GPU residency](#gpu-residency--throughput-cuda).

## Vision / detection porting traps

Inspect the parent class, constructor overrides and checkpoint shapes. YOLO11 `C3k` inherits
`C3` with parallel input branches. `C2f` and `C3k` set bottleneck expansion 1.0 while
`C3k2(c3k=False)` uses 0.5. The class branch uses depthwise 3×3 (`[C,1,kH,kW]`) then 1×1.
Check what `Forward` actually reads. Hunyuan Image 2.1 takes per-token T5-XXL and optional
ByT5 despite a CLIP parameter in the pipeline.

## Serving / production

- **Healthy process, model unavailable.** `/health` reports process liveness. `/ready` resolves
  the backend description. `/ready?model=…` checks text deployments for an exact deployment ID
  or model name. It returns 200 when a match is Ready and 503 otherwise. An alias or equivalent
  path need not match. See [HealthEndpoints](../../src/HartsyInference.API/Endpoints/HealthEndpoints.cs).
- **Batch worker stopped.** A deployment with a closed worker reports `degraded` and zero serving
  capacity. After the worker exits, a retry or redeployment starts a new worker with fresh KV storage.
  A failed request is never replayed automatically.
- **Requests stop completing.** Trace queue wait, decode loop, cancellation and exception paths.
  Check that a failed round completes or fails its sequences. For per-token slowdowns measure host
  routing readbacks and repeated scratch growth in `PagedKvCache.Gather`.
- **Process vanishes.** Native access violations can terminate the host before exception middleware
  runs. Preserve logs and dumps, check process supervision and isolate the native failure. Reproduce
  cold capture, warmed generation, eviction and teardown separately.
