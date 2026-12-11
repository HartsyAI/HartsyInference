using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Features;

/// <summary>Overrides for <see cref="Qwen3VlChatModel.Open(string, HartsyInference.Core.Backends.IBackend, Qwen3VlChatModelOptions)"/>.</summary>
public sealed record Qwen3VlChatModelOptions
{
    /// <summary>Weights elsewhere than the folder's shards: a directory of shards or one safetensors file.</summary>
    public string? WeightsPath { get; init; }

    /// <summary>The model's <c>config.json</c> text, for weights that ship without one; null reads it from the folder.</summary>
    public string? ConfigJson { get; init; }

    /// <summary>An overlay on the text model (vocabulary cut, replaced embedding rows, low-rank deltas); the model takes ownership.</summary>
    public Qwen3VlTextAdapter? TextAdapter { get; init; }

    /// <summary>Low-rank deltas on the vision tower's linear weights, by name below the tower's prefix (<c>blocks.0.attn.qkv.weight</c>); the model takes
    /// ownership. A name the tower lacks is refused.</summary>
    public IReadOnlyDictionary<string, LowRankAdjunctTerm>? VisionDeltas { get; init; }

    /// <summary>A tokenizer to use in place of the folder's <c>tokenizer.json</c> (an adapter's own tokenizer, for one).</summary>
    public ILlmTokenizer? Tokenizer { get; init; }

    /// <summary>The video resize bounds (<c>size.shortest_edge</c>, <c>size.longest_edge</c>, in pixels over the whole clip) in place of the
    /// folder's <c>video_preprocessor_config.json</c>.</summary>
    public (long Min, long Max)? VideoPixels { get; init; }

    /// <summary>A GGUF block type for the text decoder's layer projections (see <see cref="Qwen3VlTextLoadOptions.ProjectionPrecision"/>); null
    /// keeps them as stored.</summary>
    public DType? ProjectionPrecision { get; init; }

    /// <summary>A GGUF block type for <c>lm_head</c> (see <see cref="Qwen3VlTextLoadOptions.HeadPrecision"/>); null keeps it as stored.</summary>
    public DType? HeadPrecision { get; init; }

    /// <summary>Where the converted text weights are cached (see <see cref="Qwen3VlTextLoadOptions.QuantCachePath"/>).</summary>
    public string? QuantCachePath { get; init; }

    /// <summary>Backends after the one the model opens on, for a layer split: the text layers are divided over the opening backend and these, in
    /// order; the vision tower stays on the opening backend and the head goes to the last. The caller owns and disposes them. Null or empty runs
    /// every layer on the opening backend.</summary>
    public IReadOnlyList<IBackend>? ExtraStageBackends { get; init; }

    /// <summary>Layers per stage for a split, one count per stage (opening backend first), summing to the layer count. Null divides the layers in
    /// proportion to each device's free memory at load, less a reserve, the vision tower charged to the first stage and the head to the last.</summary>
    public IReadOnlyList<int>? StageLayers { get; init; }

    /// <summary>The session length a split plans the F32 KV cache for, each layer's share charged to its stage. A session that outgrows its cache
    /// doubles it by copy and holds the old and the new one at once, so plan for the largest session that will run. Default 4,096.</summary>
    public int PlannedTokens { get; init; } = 4096;

    /// <summary>With a block type requested, the model turns off <see cref="IBackend.CacheWeightCasts"/> on every device it runs on (the backends'
    /// setting changes, so give the model backends of its own): a prefill GEMM then dequantizes a packed weight transiently instead of keeping a
    /// 16-bit copy that spends the room the KV cache and activations need. True leaves the setting alone, which is faster for prefill when memory
    /// is spare. Decode steps read packed weights directly either way.</summary>
    public bool KeepPackedWeightCasts { get; init; }
}
