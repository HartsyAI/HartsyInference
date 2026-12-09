using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>A mixture-of-experts model whose routed experts can be served by a <see cref="MoeExpertOffload"/>: a device cache of
/// the hottest experts, with the rest run on the CPU.</summary>
public interface IExpertOffloadTarget
{
    /// <summary>Model width each routed expert reads and writes.</summary>
    int ExpertHiddenSize { get; }

    /// <summary>Inner width of one routed expert.</summary>
    int ExpertIntermediateSize { get; }

    /// <summary>Every routed expert projection of every MoE layer.</summary>
    IEnumerable<Tensor> EnumerateExpertWeights();

    /// <summary>Routes every MoE layer's experts through <paramref name="offload"/>; returns each MoE layer with its expert count,
    /// for seeding the cache.</summary>
    IReadOnlyList<(int Layer, int ExpertCount)> AttachExpertOffload(MoeExpertOffload offload);

    /// <summary>As <see cref="EnumerateExpertWeights"/> for the MoE layers in <c>[startLayer, endLayer)</c> only — a layer-split
    /// stage's cache excludes the weights other stages hold. Models without per-stage experts refuse by name.</summary>
    IEnumerable<Tensor> EnumerateStageExpertWeights(int startLayer, int endLayer) =>
        throw new NotSupportedException("This model does not split its expert weights by layer range.");

    /// <summary>As <see cref="AttachExpertOffload"/> for the MoE layers in <c>[startLayer, endLayer)</c> only. Models without
    /// per-stage experts refuse by name.</summary>
    IReadOnlyList<(int Layer, int ExpertCount)> AttachStageExpertOffload(MoeExpertOffload offload, int startLayer, int endLayer) =>
        throw new NotSupportedException("This model does not attach an expert offload to a layer range.");
}
