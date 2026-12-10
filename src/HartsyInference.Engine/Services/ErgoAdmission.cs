using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Models.Ergo;

namespace HartsyInference.Engine.Services;

/// <summary>What one Ergo deployment accepts: a hard limit on the context (prompt plus generation) in place of the config's 1,048,576, and the KV bytes that limit costs. The planner charges those bytes
/// to every layer, so a request the admission lets through already has its cache paid for, and a request over the limit is refused by name before any prefill.</summary>
internal sealed class ErgoAdmission(int maxContextTokens, long kvBytesPerTokenPerLayer, int layers = 64)
{
    /// <summary>The context an Ergo deployment admits unless told otherwise: 8192 tokens, about 2.1 GiB of KV for the whole 64-layer stack with the engine's F32 cache.</summary>
    internal const int DefaultMaxContextTokens = 8192;

    private int Layers { get; } = layers;

    /// <summary>Most tokens (prompt plus generation plus the cache's one spare slot) a request may use.</summary>
    internal int MaxContextTokens { get; } = maxContextTokens;

    /// <summary>KV bytes one token costs one layer: K and V, every KV head, F32.</summary>
    internal long KvBytesPerTokenPerLayer { get; } = kvBytesPerTokenPerLayer;

    /// <summary>The KV bytes one layer holds at the admitted context; the planner adds this to each layer's weights.</summary>
    internal long KvBytesPerLayerAtMaxContext => KvBytesPerTokenPerLayer * MaxContextTokens;

    /// <summary>The admission for <paramref name="config"/> at <paramref name="maxContextTokens"/>.</summary>
    internal static ErgoAdmission For(ErgoHfConfig config, int maxContextTokens = DefaultMaxContextTokens)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxContextTokens, 2);
        return new ErgoAdmission(Math.Min(maxContextTokens, config.MaxPositionEmbeddings), 2L * config.NumKeyValueHeads * config.HeadDim * sizeof(float), config.NumHiddenLayers);
    }

    /// <summary>The reason a request of <paramref name="promptTokens"/> and up to <paramref name="maxNewTokens"/> generated tokens is refused, or null when it is admitted.</summary>
    internal string? Check(int promptTokens, int maxNewTokens)
    {
        int layers = Layers;
        long needed = (long)promptTokens + Math.Max(0, maxNewTokens) + 1;
        if (needed <= MaxContextTokens) return null;
        return $"This Ergo deployment admits at most {MaxContextTokens} tokens of context; the request needs {needed} ({promptTokens} prompt + {Math.Max(0, maxNewTokens)} generated + 1) "
            + $"and would cost {needed * KvBytesPerTokenPerLayer * layers >> 20} MiB of KV for its {layers} layers. Shorten the prompt or lower max_tokens.";
    }

    /// <summary>Throws <see cref="HartsyInferenceException"/> with <see cref="Check"/>'s reason when the request is refused.</summary>
    internal void Require(int promptTokens, int maxNewTokens)
    {
        if (Check(promptTokens, maxNewTokens) is { } reason) throw new HartsyInferenceException(reason);
    }
}
