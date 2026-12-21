using HartsyInference.Audio.Weights;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

public sealed class AudioWeightConversionTests
{
    [Fact]
    public void WidensFloatingWeightsAndTracksOnlyNewTensors()
    {
        using Tensor single = new(new TensorShape(1), DType.F32);
        using Tensor half = new(new TensorShape(1), DType.F16);
        using Tensor integer = new(new TensorShape(1), DType.I64);
        half.AsSpan<Half>()[0] = (Half)1.5f;
        Dictionary<string, Tensor> raw = new() { ["single"] = single, ["half"] = half, ["integer"] = integer };
        List<Tensor> owned = [];

        try
        {
            Dictionary<string, Tensor> widened = AudioWeightConversion.ToF32(raw, owned);
            Assert.Same(single, widened["single"]);
            Assert.Same(integer, widened["integer"]);
            Assert.NotSame(half, widened["half"]);
            Assert.Same(widened["half"], Assert.Single(owned));
            Assert.Equal(DType.F32, widened["half"].DType);
            Assert.Equal(1.5f, widened["half"].AsSpan<float>()[0]);
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }
}
