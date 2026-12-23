using HartsyInference.Audio.Models.FishAudio;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Ssm;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

public sealed class Drama3PlacementBudgetTests
{
    [Fact]
    public void FixedStateIncludesEveryLinearLayerAndItsConvolutionHistory()
    {
        Qwen35HfConfig cfg = new()
        {
            HiddenSize = 32, NumLayers = 4, VocabSize = 64, NumHeads = 4, NumKvHeads = 2, HeadDim = 8,
            FullAttentionInterval = 2, LinearConvKernel = 3, LinearKeyHeadDim = 3, LinearValueHeadDim = 5,
            LinearNumKeyHeads = 2, LinearNumValueHeads = 4,
        };
        Assert.Equal(1312, FishAudioDrama3Lm.EstimateFixedStateBytes(cfg));
        Qwen35HfConfig released = cfg with
        {
            NumLayers = 40, FullAttentionInterval = 4, LinearConvKernel = 4, LinearKeyHeadDim = 128,
            LinearValueHeadDim = 128, LinearNumKeyHeads = 16, LinearNumValueHeads = 32,
        };
        Assert.Equal(65_863_680, FishAudioDrama3Lm.EstimateFixedStateBytes(released));
    }

    [Fact]
    public void CodecBudgetIncludesBothF32ConsumersAndReducesTheExpertCache()
    {
        using Tensor a = new(new TensorShape(2, 3), DType.BF16);
        using Tensor b = new(new TensorShape(7), DType.F32);
        using Tensor mask = new(new TensorShape(16, 16), DType.Bool);
        long codec = FishAudioDrama3Model.CodecWeightBudget(new Dictionary<string, Tensor>
        {
            ["weight_a"] = a, ["weight_b"] = b, ["quantizer.post_module.causal_mask"] = mask,
        });
        Assert.Equal(104, codec);
        Assert.Equal(2048, FishAudioDrama3Model.CodecWeightBudget(new Dictionary<string, Tensor> { ["other_bool"] = mask }));
        const long gib = 1L << 30;
        TextPlacementDemand baseline = new(4 * gib, 20 * gib, 4, 1024, 1024);
        TextPlacementDemand withCodec = baseline with { DenseBytes = baseline.DenseBytes + codec, KvFixedBytes = 1312 };
        TextPlacementDevice gpu = new("cuda:0", 16 * gib);
        TextPlacement before = TextPlacementPlanner.Plan(baseline, [gpu], 64 * gib, TextPlacementMode.Offload);
        TextPlacement after = TextPlacementPlanner.Plan(withCodec, [gpu], 64 * gib, TextPlacementMode.Offload);
        Assert.True(before.Feasible);
        Assert.True(after.Feasible);
        Assert.Equal(codec + 1312, before.ExpertBudgetBytes - after.ExpertBudgetBytes);
    }
}
