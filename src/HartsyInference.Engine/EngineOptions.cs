using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine;

/// <summary>Compute/model-lifecycle configuration for the inference engine, independent of any transport. The HTTP
/// server maps its own options onto this; the CLI constructs it directly.</summary>
public sealed class EngineOptions
{
    /// <summary>Create host options with a snapshot of the memory policy. A positive text streaming budget
    /// opts in to supported CPU directory loaders. The budget includes headroom and cannot relax the policy.
    /// Omit it to preserve the individual loaders' defaults.</summary>
    public static EngineOptions ForMemory(Planning.Memory.MemoryPolicy? memory, string? textStreamingBudget)
    {
        long? bytes = Planning.Memory.MemoryPolicy.ParseSize(textStreamingBudget);
        if (textStreamingBudget is not null && bytes is not > 0)
            throw new ArgumentException("Text streaming needs a positive host budget in bytes, KiB, MiB or GiB.", nameof(textStreamingBudget));
        return new EngineOptions
        {
            Memory = memory?.Snapshot(),
            Hy4FlashStreamingBudgetBytes = bytes,
            Ling33FlashStreamingBudgetBytes = bytes,
            Glm54StreamingBudgetBytes = bytes,
        };
    }

    /// <summary>Server-wide limits for placement and admission.</summary>
    public Planning.Memory.MemoryPolicy? Memory { get; set; }

    /// <summary>Explicit host working-memory budget in bytes for the local Ling-3.3-flash text reference, including
    /// 4 GiB headroom. Null disables this high-I/O CPU path. The model must already be present on disk.</summary>
    public long? Ling33FlashStreamingBudgetBytes { get; set; }

    /// <summary>Optional generation diagnostics; null preserves the ordinary execution path.</summary>
    public Diagnostics.IInferenceDiagnostics? Diagnostics { get; set; }

    /// <summary>Creates the per-request <see cref="Services.ITextStreamFilter"/> that sees every decoded text delta (tool-call parsing lives in the Tools package, not here); null, or a factory returning null, streams plain text exactly as before.</summary>
    public Func<Services.TextStreamFilterContext, Services.ITextStreamFilter?>? TextStreamFilterFactory { get; set; }

    /// <summary>Model cache directory for HuggingFace downloads (null = default <c>~/.hartsyinference/models</c>).</summary>
    public string? ModelCacheDirectory { get; set; }

    /// <summary>Low-VRAM policy for this engine's backend; null = follow the <c>vram.lowVram</c> environment
    /// variable. Hosts with a per-backend setting (the SwarmUI extension) pass it here — the env var is process-wide
    /// last-writer-wins, which breaks one-backend-per-GPU setups with differing card sizes.</summary>
    /// <remarks>Superseded by <see cref="VramPolicy"/>, which carries every lever rather than the streaming one alone.
    /// Kept because it is the shape existing hosts already pass; when both are set, <see cref="VramPolicy"/> wins.</remarks>
    public LowVramMode? LowVram { get; set; }

    /// <summary>Full VRAM policy for this engine's backends. Null falls back to <see cref="LowVram"/>, then to the
    /// environment. Set this rather than <see cref="LowVram"/> to control levers beyond weight streaming.</summary>
    public VramPolicy? VramPolicy { get; set; }

    /// <summary>Multi-device placement for this engine (component devices, shard devices); null = single-device.
    /// Can also be changed later via <c>InferenceEngine.SetPlacement</c>.</summary>
    public PlacementConfig? Placement { get; set; }

    /// <summary>Opt in to streaming Hy4 Flash text on the CPU, reading a decoder layer at a time from local storage.
    /// Budget in bytes including 4 GiB of free RAM headroom. Null keeps the resident 1 GiB checkpoint limit.
    /// Set before loading the engine. The streaming path does not load the vision tower.</summary>
    public long? Hy4FlashStreamingBudgetBytes { get; set; }

    /// <summary>Opt in to the GLM-5.4 CPU text reference with this host memory budget in bytes, including headroom.
    /// Null disables the route. This is a load admission estimate. It does not cap mapped file pages.</summary>
    public long? Glm54StreamingBudgetBytes { get; set; }

    /// <summary>Tokens per KV page for each loaded chat (dense/MoE transformer) model's <c>PagedKvPool</c>.</summary>
    public int KvPageSize { get; set; } = 16;

    /// <summary>VRAM budget (bytes) for each loaded chat model's KV pool. <see cref="HartsyInference.LLM.Transformer.PagedKvPool.PageCountForBudget"/> converts this
    /// into a page COUNT sized to the model's actual KV dimensions (numLayers × numKvHeads × headDim, F32, K+V),
    /// held as pages are handed out — a fixed page count is unsafe across model shapes. On the scheduled route a request waits its turn while the pool
    /// cannot hold it; a request larger than the whole pool is refused with 400, and a full waiting queue answers 429 with Retry-After.
    /// Default 512 MB is a conservative single-GPU-dev starting point.</summary>
    public long KvPoolBytesBudget { get; set; } = 512L * 1024 * 1024;
}
