using HartsyInference.Core.Layers.Attention;
using Xunit;

namespace HartsyInference.Core.Tests.Layers;

public sealed class AttentionProjectionPolicyTests
{
    [Fact]
    public void PreservingFloatingInputsRequiresSeparateUngatedProjections()
    {
        AttentionLayerConfig config = new() { Heads = 2, KvHeads = 2, HeadDim = 32 };
        Assert.False(config.PreserveF32QueryAndOutputInputs);
        AttentionLayerConfig preserved = config with { PreserveF32QueryAndOutputInputs = true };
        _ = new AttentionLayer(preserved);
        _ = new AttentionLayer(config with { Projection = AttentionProjection.GroupedByInput });
        _ = new AttentionLayer(config with { Gate = AttentionGate.Sigmoid });
        Assert.Throws<ArgumentException>(() => new AttentionLayer(preserved with { Projection = AttentionProjection.GroupedByInput }));
        Assert.Throws<ArgumentException>(() => new AttentionLayer(preserved with { Gate = AttentionGate.Sigmoid }));
    }
}
