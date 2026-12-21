namespace HartsyInference.Core.Configuration;

/// <summary>Knobs whose declaration could not be derived mechanically from their call site.</summary>
/// <remarks>Three shapes live here, all of which a naive <c>Knob&lt;T&gt;</c> with a constant default would get wrong:
/// <list type="bullet">
/// <item>values read raw and parsed by hand, so the default sits in the parsing expression rather than in an
/// <c>EnvSwitch</c> argument;</item>
/// <item>values that <b>clamp</b> rather than reject, where <c>17</c> means 16 and not the default;</item>
/// <item>values whose default is <b>contextual</b> — computed from GPU capability or the model's own config — which
/// are declared as nullable "override" knobs where <c>null</c> means "no opinion, keep the caller's default".</item>
/// </list>
/// Baking a constant for the contextual ones would be a real bug: <c>numerics.fp8Native</c> would turn FP8 on for
/// pre-Ada cards that cannot execute it.</remarks>
public static partial class EngineKnobs
{
    // ── Contextual defaults: null means "caller keeps its own default" ──

    /// <summary>Forces native FP8 tensor-core GEMMs on or off; unset follows the card (on for Ada SM 8.9+, off below).</summary>
    public static readonly Knob<bool?> Fp8Native =
        BoolOverride("numerics.fp8Native", KnobScope.Construction, KnobDomain.Numerics,
            "Forces native FP8 tensor-core GEMMs on or off; unset follows the card (on for Ada SM 8.9+, off below).");

    /// <summary>Native block-scaled (NVFP4/MXFP4/MXFP8) tensor-core GEMMs on Blackwell; unset is off until the path is validated on a card, after which it follows the card like <see cref="Fp8Native"/>.</summary>
    /// <remarks>Construction, not Runtime: the backend capability it feeds is what decides at OPEN whether a
    /// checkpoint's nvfp4 groups stay packed, so a value arriving after the model loaded cannot reach the path at
    /// all. Declaring it here is what makes a per-request override say so instead of reporting success.</remarks>
    public static readonly Knob<bool?> Fp4Native =
        BoolOverride("numerics.fp4Native", KnobScope.Construction, KnobDomain.Numerics,
            "Native block-scaled (NVFP4/MXFP4/MXFP8) tensor-core GEMMs on Blackwell; unset is off until validated on a card.");

    /// <summary>Where a FastFrames clip keeps its frame KV cache: unset offloads it to host memory only when it does not fit the free
    /// VRAM, true always offloads, false keeps it on the device and refuses a clip that does not fit.</summary>
    public static readonly Knob<bool?> FrameCacheOffload =
        BoolOverride("vram.frameCacheOffload", KnobScope.Runtime, KnobDomain.Vram,
            "Where a FastFrames clip keeps its frame KV cache: unset offloads it to host memory only when it does not fit the free VRAM; true always offloads; false keeps it on the device.");

    /// <summary>Forces LTX-2 two-stage (base + refine) sampling on or off; unset follows the checkpoint's config.</summary>
    public static readonly Knob<bool?> Ltx2TwoStage =
        BoolOverride("numerics.ltx2TwoStage", KnobScope.Construction, KnobDomain.Numerics,
            "Forces LTX-2 two-stage (base + refine) sampling on or off; unset follows the checkpoint's config.");

    /// <summary>Forces the Euler-ancestral LTX-2 sampler on or off; unset follows the pipeline config.</summary>
    public static readonly Knob<bool?> Ltx2Ancestral =
        BoolOverride("numerics.ltx2Ancestral", KnobScope.Runtime, KnobDomain.Numerics,
            "Forces the Euler-ancestral LTX-2 sampler on or off; unset follows the pipeline config.");

    /// <summary>Token count at which the LTX-2 sigma shift stops scaling; unset uses the config value.</summary>
    public static readonly Knob<int?> Ltx2ShiftMaxTokens =
        IntOverride("numerics.ltx2ShiftMaxTokens", KnobScope.Runtime, KnobDomain.Numerics,
            "Token count at which the LTX-2 sigma shift stops scaling; unset uses the config value.");

    /// <summary>Overrides the LTX-2 sigma shift; unset uses the config value.</summary>
    public static readonly Knob<float?> Ltx2Shift =
        FloatOverride("numerics.ltx2Shift", KnobScope.Runtime, KnobDomain.Numerics,
            "Overrides the LTX-2 sigma shift; unset uses the config value.");

    // ── Override knobs: a positive value replaces a computed decision ──

    /// <summary>MiniMax-H3 image VAE: decode the tiles block-major (each block's weights resident once for all tiles).
    /// Off restores the tile-major order, which re-streams the weights for every tile when VRAM is tight.</summary>
    public static readonly Knob<bool> VaeBlockMajorTiles =
        Bool("vae.blockMajorTiles", true, KnobScope.Runtime, KnobDomain.Vram,
            "MiniMax-H3 image VAE tiles decode block-major, so each block's weights cross the bus once per decode.");

    /// <summary>Forces MiniMax-H3 attention/MLP chunk rows; unset lets the policy size chunks from free VRAM.</summary>
    public static readonly Knob<int?> H3ChunkRows =
        IntOverride("vram.h3ChunkRows", KnobScope.Runtime, KnobDomain.Vram,
            "Forces MiniMax-H3 attention/MLP chunk rows; unset lets the policy size chunks from free VRAM.");

    /// <summary>Forces the Hunyuan3D shape-VAE decode chunk size; unset uses the caller's chunk size.</summary>
    public static readonly Knob<int?> Hy3dVaeChunk =
        IntOverride("vram.hy3dVaeChunk", KnobScope.Runtime, KnobDomain.Vram,
            "Forces the Hunyuan3D shape-VAE decode chunk size; unset uses the caller's chunk size.");

    /// <summary>Upscales each generated Paint 2.1 view 4x with Real-ESRGAN before it is baked, as upstream does. On by default: on the same views it sharpens letter edges, eyes
    /// and outlines in the baked texture; it costs about 220 s on a 12 GB card.</summary>
    public static readonly Knob<bool> PaintUpscaleViews =
        Bool("numerics.paintUpscaleViews", true, KnobScope.Construction, KnobDomain.Numerics,
            "Upscales each generated Paint 2.1 view 4x with Real-ESRGAN (RealESRGAN_x4plus.pth in the model folder) before baking, as upstream; on by default (sharper edges, about 220 s extra on a 12 GB card).");

    /// <summary>Bakes the Paint reference picture itself onto the surfaces the front camera sees, at the picture's own resolution, so a face looks like the picture's instead of
    /// the 512 px repaint (upstream has no such step and its faces melt). On by default; acts only when the reference carries alpha and its outline fits the mesh's front.</summary>
    public static readonly Knob<bool> PaintProjectReference =
        Bool("numerics.paintProjectReference", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Bakes the Paint reference picture onto the surfaces the front camera sees, at its own resolution (needs the picture's alpha); off paints the front from the generated views only, as upstream.");

    /// <summary>Decodes each X-Part part with the hierarchical FlashVDM decoder instead of the dense grid. Off by default: upstream decodes densely, FlashVDM approximates that field (0.4 to 0.7 percent of the part's extent on the test bust).</summary>
    public static readonly Knob<bool> XPartFastDecode =
        Bool("numerics.xpartFastDecode", false, KnobScope.Runtime, KnobDomain.Numerics,
            "Decodes each X-Part part with the hierarchical FlashVDM decoder (about 113 s for three parts at its finest grid of 504 cells, against 141 s for a dense 256 grid); approximates upstream's dense field and can leave small openings in thin parts; off by default.");

    /// <summary>Forces the HeartCodec scalar-decode chunk length in frames; unset uses the model's ChunkFrames.</summary>
    public static readonly Knob<int?> HeartcodecScalarChunk =
        IntOverride("vram.heartcodecScalarChunk", KnobScope.Runtime, KnobDomain.Vram,
            "Forces the HeartCodec scalar-decode chunk length in frames; unset uses the model's ChunkFrames.");

    /// <summary>Overrides the HiFTNet streaming margin in frames; unset lets the vocaler derive it from its receptive field.</summary>
    public static readonly Knob<int?> HiftStreamMargin =
        IntOverride("numerics.hiftStreamMargin", KnobScope.Runtime, KnobDomain.Numerics,
            "Overrides the HiFTNet streaming margin in frames; unset derives it from the receptive field.");

    /// <summary>Overrides the flash-attention query tile (Br); the call site still floors it at the sequence length.</summary>
    public static readonly Knob<int?> SdpaTile =
        IntOverride("numerics.sdpaTile", KnobScope.Runtime, KnobDomain.Numerics,
            "Overrides the flash-attention query tile (Br); the call site still floors it at the sequence length.");

    /// <summary>Sizes the attention query tile and its path gates from the device's total VRAM (a fixed rung per device), not from free memory, so the
    /// same shape makes the same tile on every run. Off unless set, until measured on the GPU.</summary>
    public static readonly Knob<bool?> TileFromDevice =
        BoolOverride("numerics.tileFromDevice", KnobScope.Runtime, KnobDomain.Numerics,
            "Sizes the attention query tile and its path gates from the device total VRAM, not free memory; off unless set.");

    /// <summary>Overrides the INT8 GEMM column-chunk width; a non-positive value means no chunking at all.</summary>
    /// <remarks>Non-positive maps to <c>int.MaxValue</c> at the call site, so the mapping stays there rather than in a coercion.</remarks>
    public static readonly Knob<int?> Int8NChunk =
        IntOverride("vram.int8NChunk", KnobScope.Runtime, KnobDomain.Vram,
            "Overrides the INT8 GEMM column-chunk width; a non-positive value disables chunking.");

    /// <summary>Default-ON tier of DiT step-graph capture, for architectures where it is a validated win (host-issue-bound models such as Chroma).</summary>
    /// <remarks>Shares <c>numerics.ditGraph</c> with <see cref="DitGraph"/> on purpose, so <c>=0</c> kills both tiers
    /// and <c>=1</c> forces both while unset leaves each at its own per-architecture default. Declared here rather
    /// than generated because the inventory keys by environment name and collapses the pair to one entry.</remarks>
    public static readonly Knob<bool> DitGraphDefaultOn =
        Bool("numerics.ditGraphDefaultOn", true, KnobScope.Runtime, KnobDomain.Numerics,
            "Default-ON tier of DiT step-graph capture, for architectures where the per-generation graph is a validated win.");

    // ── Knobs named after their model rather than the engine, so the first inventory missed them ──

    /// <summary>Solver order for the Wan FlowUniPC multistep scheduler; non-positive falls back to 2.</summary>
    public static readonly Knob<int> WanSolverOrder =
        Int("numerics.wanSolverOrder", 2, KnobScope.Runtime, KnobDomain.Numerics,
            "Solver order for the Wan FlowUniPC multistep scheduler; non-positive falls back to 2.",
            v => v > 0 ? v : 2);

    /// <summary>Trims the CUDA memory pool after each Wan-S2V denoise step. On unless explicitly set to 0.</summary>
    /// <remarks>Named for trimming, but it trims the ALLOCATOR, not the clip — the consumer calls
    /// <c>Backend.TrimMemoryPool()</c> and touches no frames. Beside a near-capacity pool the per-step trim prevents
    /// allocation-retry stalls rather than merely averting OOM: measured 3.44 s/step with it on against 4.23 s/step
    /// off, and 68 async-OOM retries against 169.</remarks>
    public static readonly Knob<bool> WanS2vTrim =
        Bool("vram.wanS2vTrim", true, KnobScope.Runtime, KnobDomain.Vram,
            "Trims the CUDA memory pool after each Wan-S2V denoise step, which prevents allocation-retry stalls.");

    /// <summary>Writes LTX-Video per-step diagnostics to this file.</summary>
    public static readonly Knob<string?> LtxDiagFile =
        Str("diagnostics.ltxDiagFile", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Writes LTX-Video per-step diagnostics to this file.");

    /// <summary>Enables LTX-Video per-step diagnostics on the console.</summary>
    public static readonly Knob<bool> LtxDiag =
        Bool("diagnostics.ltxDiag", false, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Enables LTX-Video per-step diagnostics on the console.");

    // ── Constant defaults that live in a hand-written parsing expression ──

    /// <summary>Worker cap for CPU kernels that fan out across cores. 0 (the default) means every core.</summary>
    /// <remarks>Turn it down when something else on the box needs headroom. It matters more than it looks: the
    /// CPU device gate is a no-op, so an LLM decode and a TTS synthesis genuinely overlap, and without one shared
    /// ceiling each would claim the whole machine and spend the difference in context switches.</remarks>
    public static readonly Knob<int> CpuThreads =
        Int("numerics.cpuThreads", 0, KnobScope.Runtime, KnobDomain.Numerics,
            "Worker cap for parallel CPU kernels; 0 means one worker per logical core.",
            v => v < 0 ? 0 : v);

    /// <summary>Host-RAM floor in GB below which the audio cache evicts a prior model before loading the next.</summary>
    public static readonly Knob<long> AudioEvictBelowGb =
        Long("vram.audioEvictBelowGb", 14L, KnobScope.Runtime, KnobDomain.Vram,
            "Host-RAM floor in GB below which the audio cache evicts a prior model before loading the next.",
            v => v > 0 ? v : 14L);

    /// <summary>Free-VRAM floor in MB below which switching audio models evicts the other resident ones first.</summary>
    /// <remarks>The minimum of the switch check: an incoming model whose weights are estimated larger raises the bar to
    /// fit them, so this alone decides only for a model already resident or one with nothing to estimate from.</remarks>
    public static readonly Knob<long> AudioEvictFreeVramFloorMb =
        Long("vram.audioEvictFreeVramFloorMb", 3072L, KnobScope.Runtime, KnobDomain.Vram,
            "Free-VRAM floor in MB below which switching audio models evicts the other resident ones first.",
            v => v > 0 ? v : 3072L);

    /// <summary>VRAM headroom in MB kept free when deciding whether to auto-promote a tensor to resident.</summary>
    public static readonly Knob<long> AutopromoteHeadroomMb =
        Long("vram.autopromoteHeadroomMb", 1536L, KnobScope.Runtime, KnobDomain.Vram,
            "VRAM headroom in MB kept free when deciding whether to auto-promote a tensor to resident.");

    /// <summary>VRAM headroom in MB that an explicit <c>PreloadWeights</c> leaves free, on Windows (where the per-process video-memory budget
    /// collapses past about 8 GiB). A weight whose upload would take the free memory below it is not made resident and streams per op instead;
    /// 0, or <c>vram.overcommitReliefMb</c> at 0, restores the unconditional preload. On other platforms an explicit preload loads everything.
    /// On every platform the PixVid placement also adds this to its headroom, streamed or not, and the pixel head's budget subtracts it
    /// (<c>ChunkPlanner.PreloadCushionBytes</c>). Its effects: attention may use half of the headroom (about 1 GiB at 2048 MB), and a pinned
    /// denoiser needs this much more free before it stays resident.</summary>
    public static readonly Knob<long> PreloadHeadroomMb =
        Long("vram.preloadHeadroomMb", 2048L, KnobScope.Runtime, KnobDomain.Vram,
            "VRAM in MB kept free. Windows: an explicit PreloadWeights leaves it free (0 = unconditional). PixVid adds it to its placement headroom on every platform, streamed or not: attention may use half of that headroom, and a pinned denoiser needs this much more free to stay resident.");

    /// <summary>Device memory in MB an explicit preload gives back when the card reports no free memory while the weights go on: the pool
    /// and the activations of the forward that follows need that room, and without it the process stalls instead of failing. Windows only;
    /// 0 turns the whole 8 GiB guard off (this relief, the preload headroom, the limit and the pool trim).</summary>
    public static readonly Knob<long> OvercommitReliefMb =
        Long("vram.overcommitReliefMb", 3072L, KnobScope.Runtime, KnobDomain.Vram,
            "Windows: device memory in MB a preload releases when the device reports no free memory part-way through it (0 = guard off).");

    /// <summary>Cap in MB on the im2col banding buffer for convolutions.</summary>
    public static readonly Knob<long> Im2colBandMb =
        Long("vram.im2colBandMb", 1024L, KnobScope.Runtime, KnobDomain.Vram,
            "Cap in MB on the im2col banding buffer for convolutions.",
            v => v > 0 ? v : 1024L);

    /// <summary>Budget in MB for INT8 resident row chunking; 0 leaves the chunker to size it.</summary>
    public static readonly Knob<long> Int8RowBudgetMb =
        Long("vram.int8RowBudgetMb", 0L, KnobScope.Runtime, KnobDomain.Vram,
            "Budget in MB for INT8 resident row chunking; 0 leaves the chunker to size it.",
            v => v > 0 ? v : 0L);

    /// <summary>Split-K factor for the GEMV kernels; -1 lets the kernel choose.</summary>
    public static readonly Knob<int> GemvKsplit =
        Int("numerics.gemvKsplit", -1, KnobScope.Runtime, KnobDomain.Numerics,
            "Split-K factor for the GEMV kernels; -1 lets the kernel choose.");

    /// <summary>Rows per block for the warp-per-row GEMV kernels. Clamped to 1..16 — out of range means the bound, not the default.</summary>
    public static readonly Knob<int> GemvWpb =
        Int("numerics.gemvWpb", 4, KnobScope.Runtime, KnobDomain.Numerics,
            "Rows per block for the warp-per-row GEMV kernels; clamped to 1..16.",
            v => Math.Clamp(v, 1, 16));

    /// <summary>Size in MB of the CUDA-graph capture arena. Clamped to 8..2048.</summary>
    public static readonly Knob<long> GraphArenaMb =
        Long("vram.graphArenaMb", 32L, KnobScope.Runtime, KnobDomain.Vram,
            "Size in MB of the CUDA-graph capture arena; clamped to 8..2048.",
            v => Math.Clamp(v, 8L, 2048L));

    /// <summary>Minimum K/V sequence length before the F16 SageAttention path is preferred; measured knee is 8192.</summary>
    public static readonly Knob<int> SageF16MinSkv =
        Int("numerics.sageF16MinSkv", 8192, KnobScope.Runtime, KnobDomain.Numerics,
            "Minimum K/V sequence length before the F16 SageAttention path is preferred; measured knee is 8192.",
            v => v > 0 ? v : 8192);

    /// <summary>Fewest query rows and keys a call needs before INT8 attention v2 takes it.</summary>
    public static readonly Knob<int> Int8AttnV2MinTokens =
        Int("numerics.int8AttnV2MinTokens", 1024, KnobScope.Runtime, KnobDomain.Numerics,
            "Fewest query rows and keys a call needs before INT8 attention v2 takes it, set by where its accuracy on real operands is measured, not by speed; non-positive keeps 1024.",
            v => v > 0 ? v : 1024);

    /// <summary>How many host-to-device transfers the H2D trace prints before going quiet.</summary>
    public static readonly Knob<int> H2dTraceLimit =
        Int("diagnostics.h2dTraceLimit", 24, KnobScope.Runtime, KnobDomain.Diagnostics,
            "How many host-to-device transfers the H2D trace prints before going quiet.");

    /// <summary>Minimum CLI log level; unparsable values fall back to Warning at the call site.</summary>
    /// <remarks>Kept as a raw string so the enum parse stays where the <c>LogLevel</c> type is visible; Core cannot see it.</remarks>
    public static readonly Knob<string?> LogLevel =
        Str("diagnostics.logLevel", null, KnobScope.Runtime, KnobDomain.Diagnostics,
            "Minimum CLI log level; unparsable values fall back to Warning.");
}
