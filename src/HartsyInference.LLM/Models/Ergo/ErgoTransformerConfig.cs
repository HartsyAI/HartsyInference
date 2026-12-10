using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Ergo;

/// <summary>Ergo's checkpoint config as the <see cref="TransformerConfig"/> <see cref="GenericTransformer"/> runs: sandwich norms with learned residual gates, per-head QK norm, interleaved
/// RoPE on the sliding-window layers and none on the global ones, ungated ReLU² feed-forwards, and (after the leading dense block) sigmoid-routed ungated experts with a per-expert output
/// norm and a shared expert with its own output norm.</summary>
public static class ErgoTransformerConfig
{
    /// <summary>The engine config for layers <paramref name="first"/> to <paramref name="first"/> + <paramref name="count"/> - 1 as a <paramref name="count"/>-layer stack (layer <paramref name="first"/> is its layer 0).</summary>
    public static TransformerConfig ForLayers(ErgoHfConfig config, int first, int count)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentOutOfRangeException.ThrowIfNegative(first);
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(first + count, config.NumHiddenLayers);
        TransformerConfig whole = From(config);
        return whole with
        {
            NumLayers = count,
            VocabSize = 4,
            GlobalLayers = [.. whole.GlobalLayers!.Skip(first).Take(count)],
            Moe = whole.Moe! with { FirstDenseLayers = Math.Max(0, config.NumDenseBlocks - first) },
        };
    }

    /// <summary>Builds the engine config for <paramref name="config"/>.</summary>
    public static TransformerConfig From(ErgoHfConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        float eps = (float)config.RmsNormEps;
        bool[] global = new bool[config.NumHiddenLayers];
        for (int i = 0; i < global.Length; i++) global[i] = config.IsGlobalLayer(i);
        MoeConfig moe = new()
        {
            NumExperts = config.NumExperts,
            NumExpertsPerTok = config.NumExpertsPerTok,
            MoeIntermediateSize = config.MoeIntermediateSize,
            Scoring = MoeScoring.Sigmoid,
            NormTopKProb = true,
            RoutedScalingFactor = (float)config.RoutedScalingFactor,
            FirstDenseLayers = config.NumDenseBlocks,
            SharedExpertIntermediateSize = config.SharedIntermediateSize,
            Activation = ActivationKind.ReluSquared,
            GatedRoutedExperts = false,
            GatedSharedExpert = false,
            SharedExpertOutputNorm = true,
            SharedExpertOutputNormEps = eps,
            ExpertOutputNorm = ExpertOutputNorm.RmsThenExpertScale,
            PostExpertNormEps = eps,
            RenormConvention = RenormConvention.AddEpsilon,
            RenormEpsilon = 1e-20f,
        };
        return new TransformerConfig
        {
            HiddenSize = config.HiddenSize,
            NumLayers = config.NumHiddenLayers,
            NumHeads = config.NumAttentionHeads,
            NumKvHeads = config.NumKeyValueHeads,
            HeadDim = config.HeadDim,
            IntermediateSize = config.FirstDenseIntermediateSize,
            VocabSize = config.VocabSize,
            MaxPositionEmbeddings = config.MaxPositionEmbeddings,
            RopeTheta = (float)config.RopeTheta,
            RmsNormEps = eps,
            AttentionBias = false,
            QkNorm = true,
            TieWordEmbeddings = false,
            Rope = RopeStyle.Interleaved,
            Activation = ActivationKind.ReluSquared,
            GatedFfn = false,
            SandwichNorm = true,
            ResidualGates = true,
            NoRopeOnGlobalLayers = true,
            GlobalLayers = global,
            SlidingWindow = config.SlidingWindow,
            Architecture = "ergo",
            Moe = moe,
        };
    }
}
