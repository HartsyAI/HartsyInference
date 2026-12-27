using HartsyInference.Core.Backends;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>Load-time context for music model descriptors: the primary backend plus, when the engine placement pools VRAM across GPUs, the ordered shard devices and the resolved LM precision policy. Single-device with <see cref="AudioLmQuant.Q4K"/> is byte-identical to the pre-placement behavior.</summary>
internal sealed record MusicLoadContext
{
    /// <summary>The engine's primary compute backend (never disposed by loaders).</summary>
    internal required IBackend Backend { get; init; }

    /// <summary>Cold CPU MusicGen admission after mapping the combined file and before private conversions.</summary>
    internal Action<MusicGenHostProfile>? BeforeMusicGenLoad { get; init; }

    /// <summary>Ordered shard stages (selector + resolved backend) when the engine placement has ≥2 <c>ShardDevices</c>; null = single-device. Backends belong to the engine pool — do not dispose.</summary>
    internal IReadOnlyList<(string Selector, IBackend Backend)>? ShardStages { get; init; }

    /// <summary>Explicit proportional split across <see cref="ShardStages"/> (null = auto by free VRAM).</summary>
    internal IReadOnlyList<float>? ShardRatios { get; init; }

    /// <summary>Resolved precision for the big codec-token LMs (YuE); other families ignore it.</summary>
    internal AudioLmQuant LmQuant { get; init; } = AudioLmQuant.Q4K;

    /// <summary>LoRAs to merge at load. Null for a plain run.</summary>
    internal LoraStack? Loras { get; init; }

    /// <summary>True when a layer-split placement is available to loaders.</summary>
    internal bool IsSharded => ShardStages is { Count: >= 2 };

    /// <summary>Runner-cache key suffix so a quant/placement/LoRA change never reuses a stale runner. Empty for the single-device Q4_K default with no LoRA that changes anything, keeping existing cache keys byte-identical. The LoRAs are described as the image keys describe them, so a strength of zero shares the base model's runner.</summary>
    internal string CacheSuffix() => Suffix(LmQuant, Loras, IsSharded ? string.Join("+", ShardStages!.Select(s => s.Selector)) : "");

    /// <summary>Preview the single-device cache key without opening a backend.</summary>
    internal static string SingleDeviceSuffix(MusicRequest request) =>
        Suffix(AudioLmQuantPolicy.Resolve(sharded: false), request.Loras, "");

    private static string Suffix(AudioLmQuant quant, LoraStack? stack, string shard)
    {
        string loras = RecipeCacheKey.DescribeLoras(stack);
        if (shard.Length == 0 && quant == AudioLmQuant.Q4K && loras.Length == 0)
        {
            return "";
        }
        return $"|lmq={quant}|shard={shard}{(loras.Length == 0 ? "" : "|" + loras)}";
    }
}
