using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.LLM.Tests.Mistral5;

public sealed class Mistral5DeltaProductTests
{
    [Fact]
    public void ThreeUpdatesDecayOnceAndReadTheFinalState()
    {
        using Tensor q = From(new TensorShape(3, 1, 2), [1f, -0.5f, 0.25f, 1f, -0.5f, 1f]);
        using Tensor k = From(new TensorShape(3, 1, 3, 2),
            [1f, 0f, 0f, 1f, 1f, 1f, 0f, 1f, 1f, 1f, 1f, 0f, -0.5f, 1f, 1f, -1f, 0.25f, 1f]);
        using Tensor v = From(new TensorShape(3, 1, 3, 1), [0.25f, -0.5f, 1f, -0.25f, 0.75f, 0.5f, 1f, -0.5f, 0.75f]);
        using Tensor decay = From(new TensorShape(3, 1), [-0.7f, -0.2f, -1.3f]);
        using Tensor beta = From(new TensorShape(3, 1, 3), [0.4f, 0.7f, 0.5f, 0.6f, 0.2f, 0.3f, 0.1f, 0.8f, 0.25f]);
        using Tensor state = From(new TensorShape(1, 1, 2), [0.2f, -0.1f]);
        using Tensor output = new(new TensorShape(3, 1, 1), DType.F32);

        GatedDeltaProductReference.Apply(output, state, q, k, v, decay, beta);

        ReadOnlySpan<float> expected = [0.34435860f, 0.046566445f, 0.35340649f];
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], output.AsReadOnlySpan<float>()[i], 6);
        Assert.Equal(-0.16758501f, state.AsReadOnlySpan<float>()[0], 6);
        Assert.Equal(0.47499244f, state.AsReadOnlySpan<float>()[1], 6);
    }

    private static Tensor From(TensorShape shape, ReadOnlySpan<float> values)
    {
        Tensor tensor = new(shape, DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }
}
