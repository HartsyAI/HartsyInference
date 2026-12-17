using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.Lora;

namespace HartsyInference.Engine.Audio;

/// <summary>The one place a music model merges the request's LoRAs, before its weights are prepared for the backend or loaded into a model.</summary>
internal static class MusicLoras
{
    /// <summary>Merges the context's LoRAs into <paramref name="textEncoder2"/> and <paramref name="transformer"/> (and, offered the same transformer layers,
    /// <paramref name="moreTransformers"/>), or returns null when the request names none.
    /// An int8 weight keeps its bytes and carries the delta beside them: a music load never quantizes. A LoRA that matches no weight is refused by name.</summary>
    /// <remarks>The dictionaries are changed in place, so they must be the load's own, not a cache's. The stack owns what it put in them and must outlive the model.</remarks>
    internal static ModelAssets.Lora.LoraStack? Merge(MusicLoadContext context, string logTag, IDictionary<string, Tensor>? textEncoder2,
        IDictionary<string, Tensor>? transformer, IReadOnlyList<IDictionary<string, Tensor>>? moreTransformers = null)
    {
        ArgumentNullException.ThrowIfNull(context);
        return RecipeLoraMerge.Apply(LoraResolver.Resolve(context.Loras), context.Backend,
            new LoraMergeTargets { TextEncoder2 = textEncoder2, Transformer = transformer, MoreTransformers = moreTransformers }, logTag, int8Policy: LoraInt8Policy.RuntimeAdjunct);
    }
}
