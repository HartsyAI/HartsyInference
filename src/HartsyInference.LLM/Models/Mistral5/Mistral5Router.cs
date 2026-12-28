using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Routing;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Shortcut MoE expert selection for the Mistral 5 score- and logit-bias variants.</summary>
public static class Mistral5Router
{
    /// <summary>Selects experts with the learned bias while combining with the original sigmoid scores.</summary>
    public static void Route(IBackend backend, Mistral5Config config, Tensor indices, Tensor weights, Tensor logits, Tensor bias)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(bias);
        MoeRouteArgs args = new(config.Experts, config.ExpertsPerToken, MoeRouteScoring.Sigmoid,
            Renormalize: true, Scale: config.RouterScale);
        if (config.RouterBiasSpace == SelectionBiasSpace.Score)
        {
            backend.MoeRoute(indices, weights, logits, args, bias);
            return;
        }

        if (backend.Device != DeviceKind.Cpu || indices.Device != DeviceKind.Cpu || weights.Device != DeviceKind.Cpu
            || logits.Device != DeviceKind.Cpu || bias.Device != DeviceKind.Cpu)
        {
            throw new NotSupportedException("Mistral 5 logit-biased expert selection requires host tensors.");
        }
        MoeReference.Route(indices, weights, logits, args, bias, null, null, SelectionBiasSpace.Logit);
    }
}
