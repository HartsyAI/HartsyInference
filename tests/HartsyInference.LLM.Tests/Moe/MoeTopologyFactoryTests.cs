using HartsyInference.Core.Moe;
using HartsyInference.Core.Backends.Routing;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Backends;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>Maps real configs onto the generic topology: a Qwen-style transformer and the pinned official DeepSeek-V4.1 config.</summary>
public sealed class MoeTopologyFactoryTests
{
    private static TransformerConfig QwenStyle(int layers = 4, int firstDense = 1, int shared = 512) => new()
    {
        HiddenSize = 256,
        NumLayers = layers,
        NumHeads = 4,
        NumKvHeads = 2,
        HeadDim = 64,
        IntermediateSize = 512,
        VocabSize = 1000,
        Moe = new MoeConfig
        {
            NumExperts = 16,
            NumExpertsPerTok = 4,
            MoeIntermediateSize = 128,
            SharedExpertIntermediateSize = shared,
            FirstDenseLayers = firstDense,
            NormTopKProb = true,
        },
    };

    [Fact]
    public void TransformerConfig_FirstDenseLayersStayDenseAndRestRouteThroughMoeConfig()
    {
        SparseModelTopology topology = MoeTopologyFactory.FromTransformer(QwenStyle(), DType.F32, sharedExpertGated: true);

        Assert.False(topology.Layers[0].IsSparse);
        for (int i = 1; i < 4; i++)
        {
            MoeLayerDescriptor moe = topology.Layers[i].Moe!;
            Assert.Equal(16, moe.ExpertCount);
            Assert.Equal(4, moe.Router.TopKDecode);
            Assert.Equal(MoeRouteScoring.Softmax, moe.Router.Scoring);
            Assert.True(moe.Router.Renormalize);
            Assert.Equal(0f, moe.Router.RenormEpsilon);
            Assert.NotNull(moe.Shared);
            Assert.True(moe.SharedIsGated);
            Assert.False(moe.Program.IsClamped);
        }
        Assert.True(topology.Capabilities.HasMixedDenseAndSparseLayers);
        Assert.Equal(DType.F32, topology.Layers[1].Moe!.Routed.Shape.WeightDType);
    }


    [Fact]
    public void FlatSigmoidLogitAdd_BiasesTheLogitWhileGroupedBiasesTheScore()
    {
        MoeConfig flat = new()
        {
            NumExperts = 8, NumExpertsPerTok = 2, MoeIntermediateSize = 16, Scoring = MoeScoring.SigmoidLogitAdd,
        };
        MoeConfig grouped = new()
        {
            NumExperts = 8, NumExpertsPerTok = 2, MoeIntermediateSize = 16, Scoring = MoeScoring.SigmoidLogitAdd,
            ExpertGroupCount = 2, ExpertGroupUsedCount = 1,
        };
        TransformerConfig Wrap(MoeConfig m) => new()
        {
            HiddenSize = 32, NumLayers = 1, NumHeads = 2, NumKvHeads = 2, HeadDim = 16, IntermediateSize = 64, VocabSize = 100, Moe = m,
        };

        Assert.Equal(SelectionBiasSpace.Logit, MoeTopologyFactory.FromTransformer(Wrap(flat)).Layers[0].Moe!.Router.BiasSpace);
        Assert.Equal(SelectionBiasSpace.Score, MoeTopologyFactory.FromTransformer(Wrap(grouped)).Layers[0].Moe!.Router.BiasSpace);
    }

    [Fact]
    public void Qwen35States_RejectsBadArgumentsWithClearErrors()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => MoeTopologyFactory.Qwen35States(0));
        Func<int, SequenceStateKind> shortList = MoeTopologyFactory.Qwen35States(4, [false, true]);
        Assert.Equal(SequenceStateKind.RecurrentState, shortList(1));
        Assert.Throws<ArgumentOutOfRangeException>(() => shortList(2));
        Assert.Throws<ArgumentOutOfRangeException>(() => shortList(-1));
    }

    [Fact]
    public void SingleGroupThatKeepsNothing_IsRejected_AndRouterRejectsOneGroup()
    {
        MoeConfig degenerate = new()
        {
            NumExperts = 8, NumExpertsPerTok = 2, MoeIntermediateSize = 16, Scoring = MoeScoring.Sigmoid,
            ExpertGroupCount = 1, ExpertGroupUsedCount = 0,
        };
        TransformerConfig config = new()
        {
            HiddenSize = 32, NumLayers = 1, NumHeads = 2, NumKvHeads = 2, HeadDim = 16, IntermediateSize = 64, VocabSize = 100, Moe = degenerate,
        };

        Assert.Throws<NotSupportedException>(() => MoeTopologyFactory.FromTransformer(config));
        Assert.Throws<ArgumentException>(() => new RouterDescriptor(8, 2, 2, MoeRouteScoring.Sigmoid, GroupCount: 1, GroupsKept: 1).Validated());
    }


    [Fact]
    public void NamedRouters_AreReportedAsHostOnly_AndTheSingleRouterConfigStaysLowerable()
    {
        // BailingMoeV2's gate and image_gate pick one router per row. No backend kernel does that, so the router must not be lowered.
        SparseModelTopology named = MoeTopologyFactory.FromTransformer(BailingMoeV2ConfigFactory.MingImageTextEncoder, DType.F32);
        SparseModelTopology single = MoeTopologyFactory.FromTransformer(BailingMoeV2ConfigFactory.LingMini2_0, DType.F32);

        Assert.False(named.Layers.First(static l => l.Moe is not null).Moe!.Router.CanLowerToBackend);
        Assert.True(single.Layers.First(static l => l.Moe is not null).Moe!.Router.CanLowerToBackend);
    }
}
