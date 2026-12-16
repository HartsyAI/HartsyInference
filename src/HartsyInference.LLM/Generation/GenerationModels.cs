using HartsyInference.Core.Backends;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Generation;

/// <summary>Picks the <see cref="IGenerationModel"/> that runs a <see cref="GenericTransformer"/> correctly: <see cref="LoopedStackModel"/> when its stack runs more than once per token
/// (<see cref="TransformerConfig.LoopCount"/>), <see cref="GenericTransformerModel"/> otherwise.</summary>
public static class GenerationModels
{
    /// <summary>The generation adapter for <paramref name="transformer"/> on <paramref name="backend"/>.</summary>
    /// <exception cref="NotSupportedException">The stack loops and a layer-split <paramref name="placement"/> was given: a looped stack runs on one device.</exception>
    public static IGenerationModel For(GenericTransformer transformer, IBackend backend, LlmPlacement? placement = null, bool preloadWeights = false)
    {
        ArgumentNullException.ThrowIfNull(transformer);
        if (transformer.Config.LoopCount <= 1) return new GenericTransformerModel(transformer, backend, placement, preloadWeights);
        if (placement is not null && !placement.IsSingle)
            throw new NotSupportedException($"This model runs its layer stack {transformer.Config.LoopCount} times per token; a layer split across devices is not implemented for it.");
        return new LoopedStackModel(transformer, backend, preloadWeights);
    }
}
