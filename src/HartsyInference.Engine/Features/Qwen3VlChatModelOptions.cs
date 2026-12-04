using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Features;

/// <summary>Overrides for <see cref="Qwen3VlChatModel.Open(string, HartsyInference.Core.Backends.IBackend, Qwen3VlChatModelOptions)"/>.</summary>
public sealed record Qwen3VlChatModelOptions
{
    /// <summary>Weights elsewhere than the folder's shards: a directory of shards or one safetensors file.</summary>
    public string? WeightsPath { get; init; }

    /// <summary>An overlay on the text model (vocabulary cut, replaced embedding rows, low-rank deltas); the model takes ownership.</summary>
    public Qwen3VlTextAdapter? TextAdapter { get; init; }

    /// <summary>A tokenizer to use in place of the folder's <c>tokenizer.json</c> (an adapter's own tokenizer, for one).</summary>
    public ILlmTokenizer? Tokenizer { get; init; }

    /// <summary>The video resize bounds (<c>size.shortest_edge</c>, <c>size.longest_edge</c>, in pixels over the whole clip) in place of the
    /// folder's <c>video_preprocessor_config.json</c>.</summary>
    public (long Min, long Max)? VideoPixels { get; init; }
}
