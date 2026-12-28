namespace HartsyInference.Core.Configuration;

/// <summary>Kernel selection, precision, fusion and solver math. These change what the engine computes.</summary>
/// <remarks>Generated from the pre-migration call sites; defaults and grammars are those the code already had.</remarks>
public static partial class EngineKnobs
{
    /// <summary>Holds the TRELLIS.2 and Pixal3D flows' transformer linear weights (the 1.3 B parameters) as F16 instead of F32: half the device memory and a
    /// faster forward; the GEMM runs in F16 with F32 accumulation. Measured against the F32 weights on the 1024 shape flow: relative L2 1.4e-4 with F32
    /// activations (CPU) and 2.6e-4 on the GPU, which also casts the activations to F16.</summary>
    public static readonly Knob<bool> FlowF16Weights =
        Bool("numerics.flowF16Weights", false, KnobScope.Runtime, KnobDomain.Numerics,
            "Holds the TRELLIS.2 and Pixal3D flows' transformer linear weights as F16 instead of F32: half the memory, a faster forward, relative L2 about 2.6e-4 against F32 weights.");

    /// <summary>Routes audio conv1d through cuDNN (1D-as-2D, TF32) instead of the direct kernel; 0 disables.</summary>
    public static readonly Knob<bool> AudioConvCudnn =
        Bool("numerics.audioConvCudnn", true, KnobScope.Runtime, KnobDomain.Numerics, "Routes audio conv1d through cuDNN (1D-as-2D, TF32) instead of the direct kernel; 0 disables.");

    /// <summary>Picks an audio conv's cuDNN engine once per power-of-two length bucket (heuristic at the bucket's length)
    /// and plans every length in it from that choice; 0 runs the heuristic for every new length.</summary>
    public static readonly Knob<bool> AudioConvLengthBuckets =
        Bool("numerics.audioConvLengthBuckets", true, KnobScope.Runtime, KnobDomain.Numerics, "Picks an audio conv's cuDNN engine once per power-of-two length bucket and plans every length in it from that choice; 0 runs the heuristic for every new length.");

    /// <summary>Kill-switch for AuraFlow's device-resident packed-token denoise loop; 0 reverts to the host reference loop.</summary>
    public static readonly Knob<bool> AuraflowPacked =
        Bool("numerics.auraflowPacked", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for AuraFlow's device-resident packed-token denoise loop; 0 reverts to the host reference loop.");

    /// <summary>Uses the fused BF16/F16 decode GEMV kernel for small-m F32-activation matmuls instead of cuBLAS GemmEx.</summary>
    public static readonly Knob<bool> Bf16Gemv =
        Bool("numerics.bf16Gemv", true, KnobScope.Runtime, KnobDomain.Numerics, "Uses the fused BF16/F16 decode GEMV kernel for small-m F32-activation matmuls instead of cuBLAS GemmEx.");

    /// <summary>Keeps Chroma's fused BFL qkv weights at conversion so blocks run one qkv GEMM plus a fused split-norm.</summary>
    public static readonly Knob<bool> ChromaFusedQkv =
        Bool("numerics.chromaFusedQkv", false, KnobScope.Construction, KnobDomain.Numerics, "Keeps Chroma's fused BFL qkv weights at conversion so blocks run one qkv GEMM plus a fused split-norm.");

    /// <summary>Selects the f16-staged wide fused ConvRot+quant kernel over the bit-identical rotate-then-quant pair.</summary>
    public static readonly Knob<bool> ConvrotWide =
        Bool("numerics.convrotWide", false, KnobScope.Runtime, KnobDomain.Numerics, "Selects the f16-staged wide fused ConvRot+quant kernel over the bit-identical rotate-then-quant pair.");

    /// <summary>Kill-switch for cuDNN convolution forward; 0 routes every 2D conv back through im2col+cuBLAS.</summary>
    public static readonly Knob<bool> ConvCudnn =
        Bool("numerics.convCudnn", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for cuDNN convolution forward; 0 routes every 2D conv back through im2col+cuBLAS.");

    /// <summary>Kill-switch for the F32 case of cuDNN convolution forward (kernels larger than 1x1; plain F32 unless the GEMM would use TF32); off keeps F32 convolutions on im2col + cuBLAS.</summary>
    public static readonly Knob<bool> ConvCudnnF32 =
        Bool("numerics.convCudnnF32", true, KnobScope.Construction, KnobDomain.Numerics, "Kill-switch for cuDNN convolution forward on F32 tensors (kernels larger than 1x1); off keeps F32 convolutions on im2col + cuBLAS.");

    /// <summary>Runs CSM's CFG cond+uncond as one B=2 batched backbone step; 0 restores the two separate stream steps.</summary>
    public static readonly Knob<bool> CsmCfgBatch =
        Bool("numerics.csmCfgBatch", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs CSM's CFG cond+uncond as one B=2 batched backbone step; 0 restores the two separate stream steps.");

    /// <summary>Replays the CSM batched B=2 CFG backbone step as one captured CUDA graph instead of the eager batched step.</summary>
    public static readonly Knob<bool> CsmCfgGraph =
        Bool("numerics.csmCfgGraph", true, KnobScope.Runtime, KnobDomain.Numerics, "Replays the CSM batched B=2 CFG backbone step as one captured CUDA graph instead of the eager batched step.");

    /// <summary>Runs the CSM/HeartMuLa frame tail on the device (CFG blend, device sampler, depth embedding gather) with one code readback per frame.</summary>
    public static readonly Knob<bool> CsmDeviceFrame =
        Bool("numerics.csmDeviceFrame", false, KnobScope.Runtime, KnobDomain.Numerics, "Opt-in: runs the CSM/HeartMuLa frame tail on the device (CFG blend, device sampler, depth embedding gather), reading back one frame's codes at a time. Changes same-seed output; off keeps the host sampler.");

    /// <summary>Kill-switch for CUDA-graph replay of CSM's steady-state one-row backbone decode step; 0 keeps it eager.</summary>
    public static readonly Knob<bool> CsmGraph =
        Bool("numerics.csmGraph", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for CUDA-graph replay of CSM's steady-state one-row backbone decode step; 0 keeps it eager.");

    /// <summary>When a cuDNN backend-graph engine heuristic candidate carries <c>CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC</c>
    /// (atomic-accumulation reductions whose float order varies run to run -- see issue #20, the Chatterbox/CosyVoice2
    /// HiFT vocoder drift traced to exactly this on one ConvTranspose1d shape), skip it and try the next heuristic
    /// candidate instead of accepting the first one that merely fits the workspace budget. Falls through to the
    /// existing direct-kernel fallback if every candidate (both heuristic modes) is nondeterministic. Shared by every
    /// caller of <see cref="HartsyInference.Cuda.CudnnPlanSearch.BuildExecutionPlan"/> (conv forward/backward-data,
    /// SDPA) -- not Chatterbox-specific.
    ///
    /// <para>Defaults ON: measured no cost on Chatterbox, CosyVoice2, Piper and Kokoro on the 3060, and no cost
    /// with cross-arm byte-identical output on the 4090 image flagships (Krea2-Turbo, Z-Image-Turbo) -- see the
    /// PR for both tables -- and it turns a real reproducibility bug into reproducible output.</para>
    ///
    /// <para>Toggling this at runtime (<see cref="KnobStore.Set{T}"/>) does not retroactively re-evaluate a plan
    /// <see cref="HartsyInference.Cuda.CudnnConv"/>'s own cache already built under the old value -- a cached
    /// plan keeps whichever engine its heuristic search picked at build time. Only plans built after the
    /// change see the new value.</para></summary>
    public static readonly Knob<bool> CudnnDeterministic =
        Bool("numerics.cudnnDeterministic", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Skips cuDNN backend-graph engines marked CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC during heuristic search, falling through to the next candidate or the direct-kernel fallback.");

    /// <summary>Refines a base LongCat-Video generation to 720p at twice the frame rate (the reference's <c>generate_refine</c>):
    /// text-to-video and image-to-video only. Needs <c>lora/refinement_lora.safetensors</c> beside the checkpoint's folder.</summary>
    public static readonly Knob<bool> LongCatRefine =
        Bool("numerics.longcatRefine", false, KnobScope.Construction, KnobDomain.Numerics,
            "Refines a base LongCat-Video clip to 720p with twice the frames, using lora/refinement_lora.safetensors (text- and image-to-video).");

    /// <summary>Keeps the dense LongCat DiT's weights as BF16 (the reference's <c>torch_dtype=torch.bfloat16</c> load) when the checkpoint is F32:
    /// the released base DiT is 54.3 GB of F32, which exceeds a 48 GB host cap and halves the bytes a streamed block moves. Off: the F32 weights as stored.</summary>
    public static readonly Knob<bool> LongCatDitBf16 =
        Bool("numerics.longcatDitBf16", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Converts a dense F32 LongCat DiT to BF16 at load, as the reference loads it (54.3 GB F32 is more than the host cap); off keeps F32.");

    /// <summary>Lets the LongCat DiT's block self-attention narrow to F16 on load (CUDA's fused cuDNN SDPA row, <c>cudnn.f32.sat</c>, instead of the F32 tiled or
    /// materialized rows). On by default on CUDA; CPU and Vulkan are not changed, and the text and audio cross-attention stay F32. <c>false</c> keeps the exact F32
    /// self-attention (a strict parity run sets it). The reference runs this attention in BF16 (flash attention). Measured on an RTX 3060 (1.6 INT8, 480x272x17, 8 steps):
    /// final latent 7.5e-4 relative RMS from the F32 arm, frames 63 dB PSNR; the call alone is 3x faster at 2,550 tokens and 4.6x to 5.8x at 16,384 to 37,440.</summary>
    public static readonly Knob<bool> LongcatAttentionF16 =
        Bool("numerics.longcatAttentionF16", true, KnobScope.Construction, KnobDomain.Numerics,
            "Narrows the LongCat DiT block self-attention to F16 on CUDA (fused cuDNN SDPA, much faster at long clips); false keeps the exact F32 self-attention.");

    /// <summary>The precision of Depth Pro 2's attention (the backbone and the focal trunk): <c>f16</c> (default) lets the CUDA backend store Q, K, P and V in 16 bits and use
    /// cuDNN's fused attention; <c>f32</c> keeps the dense F32 attention, exact; <c>bf16</c> is the same with BF16 (about 5 times the error of F16, not recommended). Read when a model loads.</summary>
    public static readonly Knob<string?> DepthPro2Attention =
        Str("numerics.depthPro2Attention", null, KnobScope.Runtime, KnobDomain.Numerics,
            "Depth Pro 2 attention precision on CUDA: f16 (default: fused cuDNN attention, about 25% faster; metric-depth error median 0.01 to 0.04%, p95 0.1 to 0.24%, single pixels up to 2 to 6%) or f32 (exact, equal to the official Python to 0.01%); bf16 is not recommended. Read when the model loads.");

    /// <summary>Lets Depth Pro 2's GEMMs and F32 attention use the backend's TF32 default (CUDA, Ampere and later) instead of plain F32. Read on every call.</summary>
    public static readonly Knob<bool> DepthPro2Tf32 =
        Bool("numerics.depthPro2Tf32", false, KnobScope.Runtime, KnobDomain.Numerics,
            "Lets Depth Pro 2's GEMMs and F32 attention use TF32 on CUDA (Ampere and later) instead of exact F32; faster, with a measured metric-depth error.");

    /// <summary>Activation dtype for opted-in DiT block/attention hot paths; 0 forces F32 instead of the default F16.</summary>
    public static readonly Knob<bool> DitF16 =
        Bool("numerics.ditF16", true, KnobScope.Runtime, KnobDomain.Numerics, "Activation dtype for opted-in DiT block/attention hot paths; 0 forces F32 instead of the default F16.");

    /// <summary>Keeps the released MovieRoll DiT's F32 weights as they are instead of casting them to F16 on load (CUDA), for a frame reference of what the F16 cast costs. Off by default:
    /// the product casts. On, the DiT is 33 GB: its blocks stream from the checkpoint (twice the bytes per block, so the plan keeps fewer resident and each forward reads more), and the
    /// GEMMs run on the exact lane (<see cref="MovieRollExactGemm"/>); expect minutes per clip on a 24 GB card, bounded by the host's memory and its page cache.</summary>
    public static readonly Knob<bool> MovieRollF32Weights =
        Bool("numerics.movieRollF32Weights", false, KnobScope.Construction, KnobDomain.Numerics,
            "Keeps the released MovieRoll DiT in F32 instead of casting its weights to F16 (a quality reference; 33 GB, much slower); off, the default, casts.");

    /// <summary>Lets the MovieRoll DiT narrow its block attention to F16 on load (the fused cuDNN SDPA row instead of the F32 tiled and materialized rows, which are about 59% of a clip's
    /// sampling). On by default on CUDA; CPU and Vulkan are not changed. <c>false</c> keeps the exact F32 attention. The cost, measured against upstream's F32 rollout on a recorded
    /// 81-frame 480x272 clip (RTX 4090, F16 weights): first windows 7.3e-3 to 3.3e-2 per forward against 5.5e-3 to 3.2e-2 with F32 attention, windows over a cache 1.4e-3 to 2.6e-3 against
    /// 9.5e-4 to 1.8e-3, every window far under the 5e-2 replay bound, and 1.3e-2 against 1.1e-4 for one first window on the exact-GEMM single-forward parity test (bound 1e-3: F16 attention
    /// fails the strict F32 parity bound, so a parity run sets this to false). Upstream ships bf16, which differs from its own F32 by 0.16 to 0.36 per forward.</summary>
    public static readonly Knob<bool> MovieRollAttentionF16 =
        Bool("numerics.movieRollAttentionF16", true, KnobScope.Construction, KnobDomain.Numerics,
            "Narrows the MovieRoll DiT block attention to F16 on CUDA (fused cuDNN SDPA, faster; about 1.3e-2 per forward against F32 attention, outside the strict F32 parity bound); false keeps the exact F32 attention.");

    /// <summary>Runs every MovieRoll DiT forward (full, per-frame, streamed window and recompute) on exact GEMMs, with CUDA's TF32 off. On by default:
    /// on the default TF32 lane the F32-attention forward fails the upstream parity bound (relative RMS 6.1e-3 against 1e-3, CUDA, RTX 3060, 334.8 s
    /// forward); on the exact lane it passes (1.124e-4, 316.0 s). Off runs the backend's default GEMM, which is faster and fails the bound.</summary>
    public static readonly Knob<bool> MovieRollExactGemm =
        Bool("numerics.movieRollExactGemm", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Runs MovieRoll DiT forwards on exact GEMMs (TF32 off on CUDA). On by default; off uses the backend's default GEMM, faster and outside the parity bound.");

    /// <summary>Loads the MovieRoll DiT's blocks from the checkpoint as the forward reaches them, on a backend with a streaming cache, instead of holding
    /// the whole F16 DiT on the host (about 15.5 GiB for the released file). Same conversion and cast, so the same bits; each forward reads the
    /// checkpoint again (about 31 GiB). Off holds the DiT resident, as before. Off by default until the SwarmUI check of the streamed path passes after
    /// the block-release and pool-trim fixes; turning it on before that check is the user's call.</summary>
    public static readonly Knob<bool> MovieRollStreamBlocks =
        Bool("numerics.movieRollStreamBlocks", false, KnobScope.Construction, KnobDomain.Numerics,
            "Loads MovieRoll DiT blocks from the checkpoint as the forward reaches them (one block of F16 host memory); off, the default, holds the whole F16 DiT on the host.");

    /// <summary>Krea 2 honours each layer's <c>full_precision_matrix_mult</c> mark (dense GEMM for marked nvfp4 layers). Off
    /// by default: marked layers run the native block-scaled GEMM, which is about 60% faster per step on Blackwell.</summary>
    public static readonly Knob<bool> Krea2FullPrecision =
        Bool("numerics.krea2FullPrecision", false, KnobScope.Construction, KnobDomain.Numerics, "Krea 2 honours each layer's full_precision_matrix_mult mark (dense GEMM for marked nvfp4 layers). Off runs marked layers on the native GEMM; 1 honours the marks.");

    /// <summary>Qwen-Image honours each fp8 layer's <c>full_precision_matrix_mult</c> mark (the 16-bit cast GEMM instead of the native
    /// fp8 one, which quantizes the activation to e4m3). Off by default: marked layers keep the native fp8 GEMM on SM 8.9+ cards. The
    /// Qwen-Image Layered fp8mixed file marks every one of its 839 fp8 layers, so on it this moves the whole DiT.</summary>
    public static readonly Knob<bool> QwenImageFullPrecision =
        Bool("numerics.qwenImageFullPrecision", false, KnobScope.Construction, KnobDomain.Numerics, "Qwen-Image honours each fp8 layer's full_precision_matrix_mult mark (16-bit cast GEMM instead of the native fp8 GEMM). Off runs marked layers on the native GEMM; 1 honours the marks.");

    /// <summary>Opt-in F16 residual stream for the FLUX.3 block loop, on backends with F16 activation kernels. It also needs
    /// <see cref="DitF16"/>, so <c>numerics.ditF16=0</c> still forces F32 everywhere. Off by default until real-weight numerics
    /// and a Swarm A/B clear their acceptance floor.</summary>
    public static readonly Knob<bool> Flux3F16 =
        Bool("numerics.flux3F16", false, KnobScope.Runtime, KnobDomain.Numerics, "Runs the FLUX.3 block loop in F16 on backends with F16 activation kernels. Off by default until real-weight numerics and a Swarm A/B pass; 1 turns it on.");

    /// <summary>F16 attention and FFN branches over Wan's F32 residual stream, for TI2V-5B and Wan 2.1 T2V-14B on backends with F16
    /// activation kernels. It also needs <see cref="DitF16"/>; false keeps the F32 path.</summary>
    public static readonly Knob<bool> WanF16 =
        Bool("numerics.wanF16", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs Wan's attention and FFN branches in F16 over the F32 residual stream (TI2V-5B and Wan 2.1 T2V-14B) on backends with F16 activation kernels; 0 keeps the F32 path.");

    /// <summary>Allows BF16 storage in the tiled attention of a JiT-World recording. Read once per recording.</summary>
    public static readonly Knob<bool> JitWorldBf16 =
        Bool("numerics.jitWorldBf16", false, KnobScope.Runtime, KnobDomain.Numerics,
            "Allows BF16 storage in tiled JiT-World recording attention on supported backends. This can change pixels. Off keeps F32. Both modes refuse F16.");

    /// <summary>Grants Lens's joint attention BF16 storage (the cuDNN BF16 row on CUDA); false keeps the F32 path. Lens refuses F16
    /// either way, because its V overflows F16, so <see cref="SdpaF16"/> does not reach it. False reproduces the F32 path's images,
    /// which BF16 shifts slightly.</summary>
    public static readonly Knob<bool> LensBf16 =
        Bool("numerics.lensBf16", true, KnobScope.Runtime, KnobDomain.Numerics, "Grants Lens's joint attention BF16 storage (the cuDNN BF16 row on CUDA); false keeps the F32 path.");

    /// <summary>CUDA-graph capture of a DiT denoise step: 0 kills both tiers, 1 forces both, unset keeps per-arch defaults.</summary>
    public static readonly Knob<bool> DitGraph =
        Bool("numerics.ditGraph", false, KnobScope.Runtime, KnobDomain.Numerics, "CUDA-graph capture of a DiT denoise step: 0 kills both tiers, 1 forces both, unset keeps per-arch defaults.");

    /// <summary>Kill-switch for the dp4a int8-activation decode GEMV kernels over Q4_K/Q6_K/Q8_0 LLM weights.</summary>
    public static readonly Knob<bool> Dp4aOn =
        Bool("numerics.dp4aOn", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for the dp4a int8-activation decode GEMV kernels over Q4_K/Q6_K/Q8_0 LLM weights.");

    /// <summary>Uses cuBLASLt's fused bias epilogue for biased Linear instead of a separate BiasAdd kernel; 0 disables.</summary>
    public static readonly Knob<bool> EpilogueFusion =
        Bool("numerics.epilogueFusion", true, KnobScope.Construction, KnobDomain.Numerics, "Uses cuBLASLt's fused bias epilogue for biased Linear instead of a separate BiasAdd kernel; 0 disables.");

    /// <summary>Enables the experimental F5-TTS DiT CUDA-graph capture; replay currently throws ILLEGAL_ADDRESS, keep off.</summary>
    public static readonly Knob<bool> F5Graph =
        Bool("numerics.f5Graph", false, KnobScope.Runtime, KnobDomain.Numerics, "Enables the experimental F5-TTS DiT CUDA-graph capture; replay currently throws ILLEGAL_ADDRESS, keep off.");

    /// <summary>Casts fp8 weights to BF16 through the old F16 and F32 staging ladder instead of the in-place route on a card without native
    /// fp8 (SM 8.0 to 8.7). Same output bits; for A/B of memory and speed on one build.</summary>
    public static readonly Knob<bool> Fp8CastLadder =
        Bool("numerics.fp8CastLadder", false, KnobScope.Construction, KnobDomain.Numerics, "Casts fp8 weights to BF16 through the old F16/F32 staging ladder instead of in place (same bits; A/B only).");

    /// <summary>Quantizes fp8 activations with the checkpoint's .input_scale rather than a per-call absmax; changes numerics.</summary>
    public static readonly Knob<bool> Fp8StaticInputScale =
        Bool("numerics.fp8StaticInputScale", true, KnobScope.Construction, KnobDomain.Numerics, "Quantizes fp8 activations with the checkpoint's .input_scale rather than a per-call absmax; changes numerics.");

    /// <summary>At Ideogram-4 checkpoint conversion, fuses each block's SwiGLU w1/w3 into one w13 weight (fp8 pairs requantized).</summary>
    public static readonly Knob<bool> FusedFfn =
        Bool("numerics.fusedFfn", false, KnobScope.Construction, KnobDomain.Numerics, "At Ideogram-4 checkpoint conversion, fuses each block's SwiGLU w1/w3 into one w13 weight (fp8 pairs requantized).");

    /// <summary>Opts LLM decode into the captured CUDA-graph step (greedy, non-JSON, dense GQA only) over the eager loop.</summary>
    public static readonly Knob<bool> GraphDecode =
        Bool("numerics.graphDecode", false, KnobScope.Runtime, KnobDomain.Numerics, "Opts LLM decode into the captured CUDA-graph step (greedy, non-JSON, dense GQA only) over the eager loop.");

    /// <summary>Experimental, off by default: a MiniMax-H3 chain conditions each later segment's carried head on the previous
    /// segment's own final video latents instead of VAE-encoding the decoded tail again, which skips that encode and its encoder
    /// upload. A numerics change (the head skips a decode and encode round trip); the soundtrack carry is unchanged.</summary>
    public static readonly Knob<bool> H3ChainCarryLatents =
        Bool("numerics.h3ChainCarryLatents", false, KnobScope.Runtime, KnobDomain.Numerics, "Experimental: a MiniMax-H3 chain carries the previous segment's video latents into the next segment's head instead of re-encoding the decoded tail; skips that VAE encode, changes output.");

    /// <summary>Kill-switch for grouped resident-int8 Linears sharing one activation rotate+quant pass across projections.</summary>
    public static readonly Knob<bool> GroupedLinear =
        Bool("numerics.groupedLinear", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for grouped resident-int8 Linears sharing one activation rotate+quant pass across projections.");

    /// <summary>Kill-switch for the fused int8 GEMM+dequant mma kernel on the shapes it is narrowed to (m >= 1024).</summary>
    public static readonly Knob<bool> Int8FusedMma =
        Bool("numerics.int8FusedMma", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for the fused int8 GEMM+dequant mma kernel on the shapes it is narrowed to (m >= 1024).");

    /// <summary>A/B layout control for the fused int8 mma GEMM: 0 picks the padded kernel (not the feature kill switch).</summary>
    public static readonly Knob<bool> Int8MmaSwizzle =
        Bool("numerics.int8MmaSwizzle", true, KnobScope.Runtime, KnobDomain.Numerics, "A/B layout control for the fused int8 mma GEMM: 0 picks the padded kernel (not the feature kill switch).");

    /// <summary>Widens the fused INT8 MMA GEMM admission bound from n&lt;=2k to n&lt;=4k, admitting LTX-2.5's ffn_up shape.</summary>
    public static readonly Knob<bool> Int8MmaWideGate =
        Bool("numerics.int8MmaWideGate", false, KnobScope.Runtime, KnobDomain.Numerics, "Widens the fused INT8 MMA GEMM admission bound from n<=2k to n<=4k, admitting LTX-2.5's ffn_up shape.");

    /// <summary>Uses the query-tiled neighborhood attention kernel (online softmax over the tile's union window) over the per-query one.</summary>
    public static readonly Knob<bool> NeighborhoodAttentionTiled =
        Bool("numerics.neighborhoodAttentionTiled", true, KnobScope.Runtime, KnobDomain.Numerics, "Uses the query-tiled neighborhood attention kernel (online softmax over the tile's union window) over the per-query one.");

    /// <summary>Rounds LongCat's activations to the BF16 grid on a BF16 or INT8 release, as the reference does: the latent input, timestep and text
    /// states (avatar DiT lines 492-495); the patch embedding; the audio embeddings and the audio projection's linears and norm (line 505,
    /// blocks.py AudioProjModel); the caption projection (y_embedder, outside autocast, line 497); each modulate_fp32 and LayerNorm_FP32 output
    /// (they cast back to the input dtype, blocks.py 56-69 and 126-134); each sub-layer output (self-attention, text cross-attention, audio
    /// cross-attention before its gate, FFN); each residual sum (lines 152-153, 178-179, 185-186 at 58eb336); the final linear's input and output;
    /// and the velocity. Gate and modulation math stays F32. Read at construction and logged at load. The F32 route is unchanged. Off by default:
    /// the CUDA avatar parity lanes exceeded the 0.2% bound with the earlier residual-only rounding, and the 4090 comparison at 9998155f6 (LC-CMP8)
    /// was worse than with the knob off (6 of 8 steps over the 2e-2 bound against 1 with it off). No A/B of this rounding is recorded yet.</summary>
    public static readonly Knob<bool> LongcatBf16Residual =
        Bool("numerics.longcatBf16Residual", false, KnobScope.Construction, KnobDomain.Numerics, "Rounds LongCat activations to BF16 on a BF16 or INT8 release, as the reference does (off by default).");

    /// <summary>LongCat's <c>int8_tensorwise</c> linears dequantize the weight and leave the activations as they are, as the release's reference computes
    /// them, instead of CUDA's resident path, which also quantizes each activation row to int8. On by default for LongCat's INT8 releases (a run
    /// with it on: step 1 noise relRMS 0.024218, against 0.026643 for weight-only before the rounding change and 0.098540 with it off, on the
    /// resident route; 4090, reference inputs, engine 1a1946df4, LC-CMP5). At engine b92f66419 with it on by default (LC-CMP7, 4090),
    /// the step-0 noise relRMS with substituted inputs is 0.025196, slightly worse than 0.024218 at 1a1946df4, so step 0 is over the 2e-2 bound. Every
    /// weight is dequantized with the reference's rounding for its input dtype (BF16 nearest-even, or the exact float32 product for float32-input
    /// layers). CUDA only: the device unpacks the weight on every call, a tiled projection once per tile. Where the backend cannot do that it
    /// dequantizes on the host instead, and that dense linear is eligible for <c>numerics.w8a8</c>, which would quantize the activations again.
    /// Off is the resident route (activations quantized per row), which is not the reference's arithmetic.</summary>
    public static readonly Knob<bool> LongcatInt8WeightOnly =
        Bool("numerics.longcatInt8WeightOnly", true, KnobScope.Construction, KnobDomain.Numerics, "LongCat INT8 linears dequantize the weight and keep the activations unquantized, as the reference does (on by default). CUDA unpacks each weight on the device on every call. Leave numerics.w8a8 off.");

    /// <summary>Builds LTX-2.5's diffusion video decoder instead of the ~40x faster conv decoder when the checkpoint has both.</summary>
    public static readonly Knob<bool> Ltx2DiffusionVae =
        Bool("numerics.ltx2DiffusionVae", false, KnobScope.Construction, KnobDomain.Numerics, "Builds LTX-2.5's diffusion video decoder instead of the ~40x faster conv decoder when the checkpoint has both.");

    /// <summary>Kill switch for folding LTX-2's per-head gate into the int8 activation rotate+quant pass (bit-identical).</summary>
    public static readonly Knob<bool> Ltx2Gatefuse =
        Bool("numerics.ltx2Gatefuse", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill switch for folding LTX-2's per-head gate into the int8 activation rotate+quant pass (bit-identical).");

    /// <summary>Stores the LTX-2 rope cos/sin tables as F16 instead of F32; faster fused QK kernel, SSIM ~0.9956 change.</summary>
    public static readonly Knob<bool> Ltx2Ropef16 =
        Bool("numerics.ltx2Ropef16", false, KnobScope.Runtime, KnobDomain.Numerics, "Stores the LTX-2 rope cos/sin tables as F16 instead of F32; faster fused QK kernel, SSIM ~0.9956 change.");

    /// <summary>Lets a token-major SDPA call permute into head-major so it can take the SageAttention kernel.</summary>
    public static readonly Knob<bool> Ltx2SageTokenmajor =
        Bool("numerics.ltx2SageTokenmajor", false, KnobScope.Runtime, KnobDomain.Numerics, "Lets a token-major SDPA call permute into head-major so it can take the SageAttention kernel.");

    /// <summary>Kill switch for LTX-2's token-major attention route, falling back to the head-major layout.</summary>
    public static readonly Knob<bool> Ltx2Tokenmajor =
        Bool("numerics.ltx2Tokenmajor", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill switch for LTX-2's token-major attention route, falling back to the head-major layout.");

    /// <summary>Runs MiniMax-Music3's AR CFG cond+uncond rows as one batched step; 0 restores separate passes.</summary>
    public static readonly Knob<bool> Mm3CfgBatch =
        Bool("numerics.mm3CfgBatch", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs MiniMax-Music3's AR CFG cond+uncond rows as one batched step; 0 restores separate passes.");

    /// <summary>Runs MiniMax Music 3's AR loop on the device: the semantic and residual draws, the depth embeddings, the feedback
    /// and the frame hiddens stay resident, and the end-of-audio check reads codes once per 256 frames. Off keeps the host loop.</summary>
    public static readonly Knob<bool> Mm3DeviceAr =
        Bool("numerics.mm3DeviceAr", false, KnobScope.Runtime, KnobDomain.Numerics, "Runs MiniMax Music 3's autoregressive loop on the device (draws, depth, feedback and frame hiddens resident; end-of-audio read once per 256 frames). Changes same-seed output; off keeps the host loop.");

    /// <summary>Also quantizes the MiniMax-Music3 depth decoder; off leaves it at checkpoint precision.</summary>
    public static readonly Knob<bool> Mm3DepthQuant =
        Bool("numerics.mm3DepthQuant", true, KnobScope.Construction, KnobDomain.Numerics, "Also quantizes the MiniMax-Music3 depth decoder; off leaves it at checkpoint precision.");

    /// <summary>Kill-switch for the modulate/affine-broadcast kernel emitting fp8 e4m3 activations straight into the next GEMM.</summary>
    public static readonly Knob<bool> ModulateEmitFp8 =
        Bool("numerics.modulateEmitFp8", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for the modulate/affine-broadcast kernel emitting fp8 e4m3 activations straight into the next GEMM.");

    /// <summary>Presence-only: setting it to ANY value (even 0) disables CUDA-graph decode in the MusicGen AR loop.</summary>
    public static readonly Knob<string?> MusicgenGraphOff =
        Str("numerics.musicgenGraphOff", null, KnobScope.Runtime, KnobDomain.Numerics, "Presence-only: setting it to ANY value (even 0) disables CUDA-graph decode in the MusicGen AR loop.");

    /// <summary>Runs the graph-decode QKV epilogue (optional QK norm, rotation, KV scatter) as one fused CUDA kernel; =0 composes it from the separate ops.</summary>
    public static readonly Knob<bool> QkvDecodeFused =
        Bool("numerics.qkvDecodeFused", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs the graph-decode QKV epilogue (optional QK norm, rotation, KV-cache scatter) as one fused CUDA kernel; outputs are bit-identical to the composed ops. =0 composes it from the separate ops.");

    /// <summary>0 disables the partial Q+K weight concat used when V's dtype differs; the all-match QKV fuse is unaffected.</summary>
    public static readonly Knob<bool> QkFusion =
        Bool("numerics.qkFusion", true, KnobScope.Construction, KnobDomain.Numerics, "0 disables the partial Q+K weight concat used when V's dtype differs; the all-match QKV fuse is unaffected.");

    /// <summary>Kill-switch for norm kernels emitting a Q8_1 sidecar so the dp4a GEMV skips a separate quantize pass.</summary>
    public static readonly Knob<bool> QuantAtProducer =
        Bool("numerics.quantAtProducer", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for norm kernels emitting a Q8_1 sidecar so the dp4a GEMV skips a separate quantize pass.");

    /// <summary>Requantizes Chroma Radiance DiT blocks to fp8 during checkpoint conversion; 0 keeps the wide BF16 weights.</summary>
    public static readonly Knob<bool> RadianceFp8 =
        Bool("numerics.radianceFp8", true, KnobScope.Construction, KnobDomain.Numerics, "Requantizes Chroma Radiance DiT blocks to fp8 during checkpoint conversion; 0 keeps the wide BF16 weights.");

    /// <summary>Feeds the conditional audio to Wan-S2V's uncond branch so CFG steers text adherence only; changes output.</summary>
    public static readonly Knob<bool> S2vTextCfg =
        Bool("numerics.s2vTextCfg", false, KnobScope.Runtime, KnobDomain.Numerics, "Feeds the conditional audio to Wan-S2V's uncond branch so CFG steers text adherence only; changes output.");

    /// <summary>Runs eligible attention calls (unmasked, equal heads, head dim 128, F16 or F32) on INT8 attention v2.</summary>
    public static readonly Knob<bool> Int8AttnV2 =
        Bool("numerics.int8AttnV2", false, KnobScope.Runtime, KnobDomain.Numerics, "Runs eligible attention calls (unmasked, equal heads, head dim 128, F16 or F32) on INT8 attention v2: INT8 QK, u8 P times s8 V.");

    /// <summary>Gives INT8 attention v2 one V scale per channel per 128-key tile instead of one per channel over the sequence.</summary>
    public static readonly Knob<bool> Int8AttnV2VTile =
        Bool("numerics.int8AttnV2VTile", true, KnobScope.Runtime, KnobDomain.Numerics, "Gives INT8 attention v2 one V scale per channel per 128-key tile instead of one per channel over the sequence.");

    /// <summary>Runs INT8 attention v2's PV product in F16 against the running maximum instead of u8 P times s8 V.</summary>
    public static readonly Knob<bool> Int8AttnV2F16Pv =
        Bool("numerics.int8AttnV2F16Pv", false, KnobScope.Runtime, KnobDomain.Numerics, "Runs INT8 attention v2's PV product in F16 against the running maximum instead of u8 P times s8 V: slower, and it keeps the keys below u8 P's step.");

    /// <summary>Rotates INT8 attention v2's Q and centered K rows with the pinned Hadamard before they are quantized.</summary>
    public static readonly Knob<bool> Int8AttnV2Rotate =
        Bool("numerics.int8AttnV2Rotate", false, KnobScope.Runtime, KnobDomain.Numerics, "Rotates INT8 attention v2's Q and centered K rows before they are quantized: a 4-point Hadamard up to 256 keys, the signed 128-point one past that.");

    /// <summary>Selects the INT8 SageAttention kernel for attention; =0 disables it (any non-0 value leaves it on).</summary>
    public static readonly Knob<bool> SageAttn =
        Bool("numerics.sageAttn", true, KnobScope.Runtime, KnobDomain.Numerics, "Selects the INT8 SageAttention kernel for attention; =0 disables it (any non-0 value leaves it on).");

    /// <summary>Kill-switch for collapsing post-attn norm + residual add + pre-FFN norm into one LLM decode kernel.</summary>
    public static readonly Knob<bool> SandwichFusion =
        Bool("numerics.sandwichFusion", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for collapsing post-attn norm + residual add + pre-FFN norm into one LLM decode kernel.");

    /// <summary>Kill-switch for running a large MoE batch's expert GEMMs as grouped cuBLAS calls over a single dequantized weight stack.</summary>
    public static readonly Knob<bool> MoeGroupedGemm =
        Bool("numerics.moeGroupedGemm", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs the expert GEMMs of a large MoE batch as three grouped cuBLAS calls per row batch over one dequantized stack of the layer's experts; =0 returns to one GEMM per expert.");

    /// <summary>Kill-switch for the Gated DeltaNet prefill scan that stages its tokens in shared memory (ssm_prefill_f32.ptx).</summary>
    public static readonly Knob<bool> SsmScanStaged =
        Bool("numerics.ssmScanStaged", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Runs the CUDA Gated DeltaNet prefill scan with a half-warp per state row and 16-token chunks of k, q, v and the per-token " +
            "gates staged in shared memory; =0 returns to one warp per state row reading every token from global memory.");

    /// <summary>Kill-switch for the MoE prefill expert GEMMs that read the quantized expert stacks directly (moe_grouped_mma).</summary>
    public static readonly Knob<bool> MoeGroupedMma =
        Bool("numerics.moeGroupedMma", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Runs the expert GEMMs of a large MoE batch from the resident quantized expert stacks, dequantizing each weight tile into " +
            "shared memory as BF16 for mma.sync (Q4_K, Q5_K, Q6_K, Q8_0); =0 returns to the grouped cuBLAS calls over a dequantized stack.");

    /// <summary>Under expert offload, whether a large MoE batch (prefill) runs its routed experts as one grouped device call over the cached
    /// experts and the misses uploaded for the call, instead of the host-routed per-expert loop.</summary>
    public static readonly Knob<bool> MoeGroupedOffload =
        Bool("numerics.moeGroupedOffload", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Under expert offload, routes a large MoE batch (more than 16 tokens) on the device and runs every routed expert in one " +
            "grouped call: the experts the device cache holds from their cached copies, the misses from copies uploaded in one batch for " +
            "the call and released after it (the cache's plan, pins, admissions and stats are the loop's; misses count as streamed). =0 " +
            "returns to the host-routed per-expert loop with its CPU experts. Needs numerics.moeIndexed.");

    /// <summary>Pipelines a many-pass Qwen4 prefill across a two-stage layer split: the second stage runs pass N while the first runs
    /// pass N + 1.</summary>
    public static readonly Knob<bool> Qwen4StagePipeline =
        Bool("numerics.qwen4StagePipeline", true, KnobScope.Runtime, KnobDomain.Numerics,
            "On a Qwen4 split across two stages (two GPUs), runs a prompt of several passes as a pipeline: the second stage works on " +
            "pass N on its own thread while the first stage runs pass N + 1. The passes are the same with the pipeline on or off (their " +
            "size is the prefill's rule: numerics.qwen4SplitPasses on a split, else 2,048 rows halved on an out-of-memory retry). Each " +
            "stage runs its passes in order on the inputs the serial passes give it, so the rows are the serial result to the bit when " +
            "both take the same routes (a grouped expert call declined for room is the one thing that can differ). =0 runs the passes " +
            "one after another. Off while diagnostics.stageProfile is on.");

    /// <summary>Whether a Qwen4 prompt on a two-stage split is cut into 512- or 1,024-row passes (the pipeline's sizes) instead of 2,048.</summary>
    public static readonly Knob<bool> Qwen4SplitPasses =
        Bool("numerics.qwen4SplitPasses", false, KnobScope.Runtime, KnobDomain.Numerics,
            "On a Qwen4 placement whose layers sit on exactly two stages, cuts a prompt of 1,024 rows or more into passes of 512 rows " +
            "(up to 4,096 rows) or 1,024 rows (longer) instead of 2,048, whether or not the passes are pipelined, so the second stage " +
            "starts sooner. On a device the partition moves rounding (the passes' GEMMs and the selection see different row counts). " +
            "Off by default (it did not pass the parity gate set for it; the measurements are in the PR that added it): 2,048-row passes " +
            "of a single stage. Either size is halved only when a pass runs out of device memory. The exact knobs keep their own sizes.");

    /// <summary>Whether a Qwen4 pass whose keys are all visible attends through the paged union prefill kernel (F16 tensor cores) instead of
    /// the F32 per-row decode.</summary>
    // TODO(qwen4): this route closes the prefill gap to llama.cpp but failed its accuracy gate. Make the F32 route as fast, or find the F16 operand that breaks
    // the gate and keep the rest, then retire this knob (numbers: the Qwen4 pod-gate row in docs/Checklists/MODEL_STATUS_LLM.md).
    public static readonly Knob<bool> Qwen4DensePaged =
        Bool("numerics.qwen4DensePaged", false, KnobScope.Runtime, KnobDomain.Numerics,
            "On the device selection route, a Qwen4 pass of 64 or more rows whose keys are all visible (below the indexer budget) " +
            "attends through the paged union prefill kernel with each row's page line the identity: the same keys, read 16 rows at a " +
            "time on F16 tensor cores (F16 query, key and probability operands, F32 accumulation). Changes numerics. Off by default (it " +
            "did not pass the parity gate set for it; the measurements are in the PR that added it): the F32 per-row decode over the " +
            "cache. The exact knobs take the host route and never reach it.");

    /// <summary>Kill-switch for the tiled CUDA indexer-score kernel (many query tokens over F32 keys; bit-identical to the warp kernel).</summary>
    public static readonly Knob<bool> IndexerScoresTiled =
        Bool("numerics.indexerScoresTiled", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Scores 8 or more query tokens against F32 indexer keys (the Qwen4 selection prefill) with a kernel that stages 32 keys " +
            "and 8 tokens per block in shared memory; the values are the warp-per-score kernel's to the bit. =0 keeps the warp kernel.");

    /// <summary>Kill-switch for the register-resident RMSNorm + Q8_1 sidecar kernels (bit-identical to the shared-memory ones) used by LLM graph decode.</summary>
    public static readonly Knob<bool> NormFast =
        Bool("numerics.lmNormFast", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs the fused RMSNorm and add-RMSNorm Q8_1 kernels of LLM decode in registers with two barriers instead of nine; outputs are bit-identical. =0 returns to the shared-memory tree.");

    /// <summary>Kill-switch for the 1024-thread RMSNorm + Q8_1 kernels of LLM decode (any row width that is a multiple of 256 up to 8192).</summary>
    public static readonly Knob<bool> NormWide =
        Bool("numerics.lmNormWide", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs the fused RMSNorm and add-RMSNorm Q8_1 kernels of LLM decode on up to 1024 threads with the row staged in shared memory, at every width that is a multiple of 256 up to 8192 (hidden 2560, 3072, 5120 ... included); outputs are bit-identical. =0 returns to numerics.lmNormFast's kernels.");

    /// <summary>Kill-switch for folding each graph-decode layer's final residual add (and an MoE layer's slot combine) into the next layer's input RMSNorm.</summary>
    public static readonly Knob<bool> DecodeResidualFold =
        Bool("numerics.decodeResidualFold", true, KnobScope.Runtime, KnobDomain.Numerics, "In the CUDA-graph decode step, adds each layer's FFN output to the residual inside the next layer's input norm (and an MoE layer's expert combine too), one launch instead of two or three; outputs are bit-identical. =0 keeps the separate kernels.");

    /// <summary>Kill-switch for the decode attention combine kernel emitting the Q8_1 copy of its output for the o-projection.</summary>
    public static readonly Knob<bool> AttnCombineQ8 =
        Bool("numerics.attnCombineQ8", true, KnobScope.Runtime, KnobDomain.Numerics, "Has the decode attention's combine kernel also write the int8 (Q8_1) copy of its output, so the o-projection skips its own quantize launch; outputs are bit-identical. =0 keeps the separate quantize.");

    /// <summary>Kill-switch for the grouped-query flash-decoding kernel: one block per KV head reads the cache once for all of its query heads.</summary>
    public static readonly Knob<bool> FlashDecodeGqa =
        Bool("numerics.flashDecodeGqa", true, KnobScope.Runtime, KnobDomain.Numerics, "Decodes one query row per sequence with the grouped-query flash-decoding kernel (the KV cache is streamed once per KV head, not once per query head); =0 returns to the split-K kernel with one block per query head.");

    /// <summary>Kill-switch for the tensor-core causal FlashAttention-2 kernel used for LLM prefill and draft-verify blocks.</summary>
    public static readonly Knob<bool> Fa2Prefill =
        Bool("numerics.fa2Prefill", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs causal LLM attention over a block of 16 or more query rows with the F16 tensor-core FlashAttention-2 kernel (F32 accumulate); =0 returns to the per-row F32 kernel.");

    /// <summary>Kill-switch for the paged block attention (CUDA row F.11): many one-row sequences over shared pages, such as a sparse
    /// selection's prefill, attended 16 rows at a time on F16 tensor cores (F32 accumulate). Off returns them to the per-row F32 decode.</summary>
    public static readonly Knob<bool> PagedPrefillF16 =
        Bool("numerics.pagedPrefillF16", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Attends many one-row sequences over shared pages (a sparse selection's prefill) 16 rows at a time with the F16 tensor-core " +
            "kernel (F32 accumulate); =0 returns them to the per-row F32 decode.");

    /// <summary>Kill-switch for the device-resident routed-expert stage of MoE decode (router, expert ids and expert GEMVs stay on the device).</summary>
    public static readonly Knob<bool> MoeIndexed =
        Bool("numerics.moeIndexed", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs the routed experts of a small MoE batch (decode) entirely on the device with expert-indexed GEMVs; =0 returns to the host-routed per-expert loop.");

    /// <summary>Kill-switch for the fused MoE decode stage of the models that opt in (<c>MoeConfig.FusedDecode</c>).</summary>
    public static readonly Knob<bool> MoeFused =
        Bool("numerics.moeFused", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs the routed and shared experts of a decode-sized MoE batch as one fused stage (gate/up with the activation, then down with the weighted sum) on models that opt in; =0 returns to the separate expert-indexed ops. Under expert offload the fused stage also needs numerics.moeIndexed.");

    /// <summary>Loads a Qwen4 GGUF's Gated DeltaNet output projection as its Q8_0 blocks and runs it on a GEMV that keeps the F32 input.</summary>
    public static readonly Knob<bool> Qwen4SsmOutQ8 =
        Bool("numerics.qwen4SsmOutQ8", false, KnobScope.Construction, KnobDomain.Numerics,
            "Loads a Qwen4 GGUF's Gated DeltaNet output projection (ssm_out) with its Q8_0 blocks moved to grouped order and runs it on a " +
            "Q8_0 GEMV that reads the F32 input (IBackend.LinearF32Input), half the bytes per token; off by default: against a reference " +
            "with the same weights its mean KL over 97 forced steps rose by 7% at 2k and 92% at 8k (top-1 no lower), past the 10% gate. " +
            "=0 widens it to F16 for the permutation.");

    /// <summary>Runs a Qwen4 one-token text step past the attention budget as device-position work (<c>Qwen4Model.SelectedAttentionStep</c>).</summary>
    public static readonly Knob<bool> Qwen4DeviceSelectionStep =
        Bool("numerics.qwen4DeviceSelectionStep", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Runs a Qwen4 one-token text step past the attention budget with its selection counts on the device (the row, the complete " +
            "groups, the attended length and the pooled group read from device buffers), so a step graph can replay it, graphs on or off; " +
            "=0 runs the multi-row selection route for every step. The paged decode splits its work by the bound (the kept groups and a " +
            "whole own group), not the length, so on steps whose own group is not full the sums run in another order than the multi-row " +
            "route's: within 1e-4 at the real model's 512 kept groups of 4 (Qwen4StepGraphCudaTests).");

    /// <summary>Replays the Qwen4 one-token decode step from captured CUDA graphs, per stretch of layers that captures (see <c>Qwen4Model.UseStepGraph</c>).</summary>
    public static readonly Knob<bool> Qwen4StepGraph =
        Bool("numerics.qwen4StepGraph", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Replays the Qwen4 one-token decode step from captured CUDA graphs where its layers allow it; =0 runs every step eagerly. A " +
            "stage with an expert offload runs eagerly (StepGraphCounters counts it). A text step past the attention budget replays when it " +
            "selects on the device (numerics.qwen4DeviceSelectionStep); past the budget a step after an image, or one on the multi-row " +
            "selection, runs eagerly. A text step after an image within the budget replays too, rotating from its own device position. " +
            "The replay runs the eager step's kernels, so the " +
            "results are the same. The capture is thread-local (CaptureGraph): another thread's or another model's allocations during it " +
            "are not refused; a failed capture runs that step eagerly, and repeated failures turn the graphs off for the model. A capture " +
            "or launch that runs out of device memory is not counted: every graph on that device is released and that stretch of layers " +
            "runs eagerly for its own back-off (16 steps, doubling while it keeps running out) before capturing again. A settings change " +
            "(or a request's own knob profile) captures again, so a replay runs the kernels the settings choose now.");

    /// <summary>Runs the Qwen4 n-gram layer of a one-token text step on its device stage (see <c>Qwen4Model.DeviceNgram</c>); read when the model is
    /// built.</summary>
    public static readonly Knob<bool> Qwen4DeviceNgram =
        Bool("numerics.qwen4DeviceNgram", true, KnobScope.Construction, KnobDomain.Numerics,
            "Runs the gate and dilated conv of the Qwen4 n-gram layer of a one-token text step on the device (the host still hashes the " +
            "ids and reads the table rows), so the stream stays there and the step graph captures the whole step. Read when the model " +
            "is loaded, with numerics.sdpaNoTf32: the exact mode keeps the host layer; =0 keeps it everywhere. A change takes effect at " +
            "the next load.");

    /// <summary>Runs the Qwen4 n-gram layer of a many-row pass on its device stage (<c>Qwen4PleLayer.ForwardRows</c>).</summary>
    public static readonly Knob<bool> Qwen4DeviceNgramRows =
        Bool("numerics.qwen4DeviceNgramRows", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Runs the gate, norm and dilated conv of the Qwen4 n-gram layer of a prefill pass (and of a step numerics.qwen4DeviceNgram " +
            "leaves eager) on the device stage, its F32 RMSNorm included; the host still reads the table rows. =0 runs the layer on the " +
            "host as before (its norm accumulates in double), which the old-routes profile pins.");

    /// <summary>Runs a many-row gated residual read with hc_gated_rows.ptx instead of composing it from separate ops.</summary>
    public static readonly Knob<bool> HcGatedRows =
        Bool("numerics.hcGatedRows", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Runs the gated residual read of more rows than the fused decode kernels hold (a Qwen4 prefill pass) as two elementwise " +
            "launches of hc_gated_rows.ptx around the projections; =0 composes it from the separate ops as before (a different " +
            "rounding), which the old-routes profile pins.");

    /// <summary>Under expert offload, whether the fused decode stage uploads a missed expert for the call instead of computing it on the CPU.</summary>
    public static readonly Knob<bool> MoeFusedStreamMisses =
        Bool("numerics.moeFusedStreamMisses", true, KnobScope.Runtime, KnobDomain.Numerics, "Under expert offload, the fused MoE decode stage uploads each expert the device cache does not hold for that call and runs it with the cached ones (the cache and its admissions are unchanged; such rows count as streamed); =0 computes those experts on the CPU instead. Applies only where the fused stage runs (numerics.moeFused and numerics.moeIndexed on).");

    /// <summary>Readers that bring a layer's routed experts from a memory-mapped checkpoint into the page cache before the host-routed
    /// per-expert loop uploads them (<see cref="Memory.Host.MappedTensorPrefetch"/>), and a layer's weights before the ERNIE-5.5 stage preload
    /// uploads them; 0 turns the prefetch off.</summary>
    public static readonly Knob<int> MoeExpertPrefetchThreads =
        Int("numerics.moeExpertPrefetchThreads", 16, KnobScope.Runtime, KnobDomain.Numerics,
            "Threads that read a layer's selected routed experts from the mapped checkpoint in parallel before the host-routed per-expert loop runs them, and a layer's weights ahead of the ERNIE-5.5 stage preload; =0 turns it off. A network volume serves one reader far slower than several.",
            static v => Math.Clamp(v, 0, 64));

    /// <summary>Runs cuDNN convolutions channels-last, transposing activations and weights around the call; 0 keeps them
    /// NCHW.</summary>
    public static readonly Knob<bool> ConvChannelsLast =
        Bool("numerics.convChannelsLast", true, KnobScope.Runtime, KnobDomain.Numerics, "Runs cuDNN convolutions channels-last (NHWC/NDHWC), transposing around the call, where its tensor-core engines are ~4x faster; 0 keeps them NCHW.");

    /// <summary>Routes F16 attention at head dims the cuDNN fused engine serves slowly (256) through the engine's own
    /// flash kernel; 0 keeps cuDNN.</summary>
    public static readonly Knob<bool> FlashF16 =
        Bool("numerics.flashF16", true, KnobScope.Runtime, KnobDomain.Numerics, "Routes F16 attention at head dim 256 through the engine's own F32-accumulate flash kernel instead of cuDNN; 0 keeps cuDNN.");

    /// <summary>Routes scaled-dot-product attention through cuDNN's fused flash engine; 0 falls back to materialized paths.</summary>
    public static readonly Knob<bool> SdpaCudnn =
        Bool("numerics.sdpaCudnn", true, KnobScope.Runtime, KnobDomain.Numerics, "Routes scaled-dot-product attention through cuDNN's fused flash engine; 0 falls back to materialized paths.");

    /// <summary>Builds the SeedVR2 VAE with F32 activations instead of the default CUDA BF16 (which halves the peak).</summary>
    public static readonly Knob<bool> Seedvr2VaeF32 =
        Bool("numerics.seedvr2VaeF32", false, KnobScope.Construction, KnobDomain.Numerics, "Builds the SeedVR2 VAE with F32 activations instead of the default CUDA BF16 (which halves the peak).");

    /// <summary>Overrides the SeedVR2 DiT packing the VRAM policy would choose: <c>q8</c> packs the linear weights to Q8_0, <c>off</c> keeps fp16. Unset follows the policy.</summary>
    public static readonly Knob<string?> Seedvr2Packing =
        Str("numerics.seedvr2Packing", null, KnobScope.Runtime, KnobDomain.Numerics, "Overrides the SeedVR2 DiT packing the VRAM policy would choose: 'q8' packs the linear weights to Q8_0, 'off' keeps fp16. Unset follows the policy.");

    /// <summary>Default for prompt-lookup speculative decoding when the request omits it; greedy non-JSON requests only.</summary>
    public static readonly Knob<bool> SpecDecode =
        Bool("numerics.specDecode", false, KnobScope.Runtime, KnobDomain.Numerics, "Default for prompt-lookup speculative decoding when the request omits it; greedy non-JSON requests only.");

    /// <summary>Uses the row-parallel SSM delta-rule recurrence kernel; 0 falls back to the legacy block-per-row kernel.</summary>
    public static readonly Knob<bool> SsmDeltaV2 =
        Bool("numerics.ssmDeltaV2", true, KnobScope.Runtime, KnobDomain.Numerics, "Uses the row-parallel SSM delta-rule recurrence kernel; 0 falls back to the legacy block-per-row kernel.");

    /// <summary>Uses the row-parallel warp-per-row SSM delta-rule step kernel over the legacy block-per-head one.</summary>
    public static readonly Knob<bool> SsmDeltaWarprow =
        Bool("numerics.ssmDeltaWarprow", true, KnobScope.Runtime, KnobDomain.Numerics, "Uses the row-parallel warp-per-row SSM delta-rule step kernel over the legacy block-per-head one.");

    /// <summary>Kill-switch for Qwen3.5's on-device single-token step in both the attention and gated-DeltaNet layers.</summary>
    public static readonly Knob<bool> SsmDeviceStep =
        Bool("numerics.ssmDeviceStep", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for Qwen3.5's on-device single-token step in both the attention and gated-DeltaNet layers.");

    /// <summary>Kill-switch for Qwen3.5's gated-DeltaNet prefill on the backend's conv/recurrence kernels; 0 runs the parallel host reference.</summary>
    public static readonly Knob<bool> SsmDevicePrefill =
        Bool("numerics.ssmDevicePrefill", true, KnobScope.Runtime, KnobDomain.Numerics, "Kill-switch for Qwen3.5's gated-DeltaNet prefill on the backend's conv/recurrence kernels; 0 runs the parallel host reference.");

    /// <summary>0 disables CUDA-graph capture/replay of the SSM (Qwen3.5-class) greedy decode step.</summary>
    public static readonly Knob<bool> SsmGraph =
        Bool("numerics.ssmGraph", true, KnobScope.Runtime, KnobDomain.Numerics, "0 disables CUDA-graph capture/replay of the SSM (Qwen3.5-class) greedy decode step.");

    /// <summary>Casts VAE weights to F32 at recipe load instead of the default BF16 on BF16-capable backends.</summary>
    public static readonly Knob<bool> VaeF32 =
        Bool("numerics.vaeF32", false, KnobScope.Construction, KnobDomain.Numerics, "Casts VAE weights to F32 at recipe load instead of the default BF16 on BF16-capable backends.");

    /// <summary>Runs large-M float Linears as per-channel-int8 weight x per-row-int8 activation IMMA GEMM; lossy.</summary>
    public static readonly Knob<bool> W8a8 =
        Bool("numerics.w8a8", false, KnobScope.Runtime, KnobDomain.Numerics, "Runs large-M float Linears as per-channel-int8 weight x per-row-int8 activation IMMA GEMM; lossy.");

}
