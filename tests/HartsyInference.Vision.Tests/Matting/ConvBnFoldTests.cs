using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Annotators;

namespace HartsyInference.Vision.Tests.Matting;

public sealed class ConvBnFoldTests
{
    /// <summary>Folding a 16-bit checkpoint reads widened copies nothing else holds: a collection during the fold must not free them.</summary>
    [Fact]
    public void FoldOfHalfWeights_SurvivesCollectionsAndMatchesTheF32Fold()
    {
        const int outputs = 64, inputs = 512;
        Dictionary<string, Tensor> single = new()
        {
            ["conv.weight"] = Values(new TensorShape(outputs, inputs, 3, 3)), ["conv.bias"] = Values(new TensorShape(outputs)),
            ["bn.weight"] = Values(new TensorShape(outputs)), ["bn.bias"] = Values(new TensorShape(outputs)),
            ["bn.running_mean"] = Values(new TensorShape(outputs)), ["bn.running_var"] = Values(new TensorShape(outputs)),
        };
        Dictionary<string, Tensor> half = single.ToDictionary(entry => entry.Key, entry => entry.Value.CastTo(DType.F16));
        (Tensor expectedW, Tensor expectedB) = ConvBnFold.Fold(single, "conv", "bn", 1e-5f);
        using CancellationTokenSource done = new();
        Thread collector = new(() =>
        {
            while (!done.IsCancellationRequested)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }
        });
        collector.Start();
        try
        {
            for (int round = 0; round < 40; round++)
            {
                (Tensor w, Tensor b) = ConvBnFold.Fold(half, "conv", "bn", 1e-5f);
                Assert.True(expectedW.AsReadOnlySpan<float>().SequenceEqual(w.AsReadOnlySpan<float>()), $"weights differ in round {round}");
                Assert.True(expectedB.AsReadOnlySpan<float>().SequenceEqual(b.AsReadOnlySpan<float>()), $"biases differ in round {round}");
                w.Dispose();
                b.Dispose();
            }
        }
        finally
        {
            done.Cancel();
            collector.Join();
        }
    }

    // Multiples of 1/8 from 1/8 to 8, which half precision holds exactly.
    private static Tensor Values(TensorShape shape)
    {
        Tensor t = new(shape, DType.F32);
        Span<float> values = t.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (i % 64 + 1) / 8f;
        return t;
    }
}
