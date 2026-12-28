using HartsyInference.Audio.Models.Codecs;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.SpectroStream;

public sealed class ResidualVectorQuantizerTests
{
    private const string First = "quantizer.vq.layers.0._codebook.embed";
    private const string Second = "quantizer.vq.layers.1._codebook.embed";

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedStackedCopyReleasesCompletedLevelsAndAllowsRetry(bool half)
    {
        using Tensor source = new(new TensorShape(3, 4, 2), DType.F32);
        source.AsSpan<float>().Fill(3f);
        using Tensor table = source.CastTo(half ? DType.F16 : DType.F32);
        using ResidualVectorQuantizer quantizer = new(3, 4, 2);
        List<Tensor> copies = [];
        Assert.Throws<OutOfMemoryException>(() => quantizer.LoadStacked(table, level =>
        {
            if (copies.Count == 2) throw new OutOfMemoryException("Injected final level failure.");
            Tensor copy = level.CastTo(DType.F32);
            copies.Add(copy);
            return copy;
        }));
        Assert.Collection(copies, AssertDisposed, AssertDisposed);
        Assert.Empty(quantizer.EnumerateWeights());

        quantizer.LoadStacked(table);
        table.Dispose();
        float[] decoded = new float[2];
        quantizer.DecodeFrameMajor([0, 1, 2], 1, 3, decoded);
        Assert.Equal(new[] { 9f, 9f }, decoded);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DictionaryReplacementRetainsReusedLevelsAndNeverOwnsBorrowedInputs(bool useView)
    {
        using Tensor table = new(new TensorShape(2, 4, 2), DType.F32);
        table.AsSpan<float>().Fill(2f);
        using Tensor borrowed = new(new TensorShape(4, 2), DType.F32);
        borrowed.AsSpan<float>().Fill(7f);
        using Tensor half = borrowed.CastTo(DType.BF16);
        ushort original = half.AsReadOnlySpan<ushort>()[0];
        using ResidualVectorQuantizer quantizer = new(2, 4, 2);
        quantizer.LoadStacked(table);
        Tensor[] stacked = [.. quantizer.EnumerateWeights()];

        Dictionary<string, Tensor> weights = new() { [First] = borrowed };
        Assert.Throws<KeyNotFoundException>(() => quantizer.LoadWeights(weights, "quantizer"));
        Assert.Equal(stacked, quantizer.EnumerateWeights());
        using Tensor? view = useView ? stacked[0].Reshape(new TensorShape(4, 2)) : null;
        weights[Second] = view ?? stacked[0];
        quantizer.LoadWeights(weights, "quantizer");
        AssertDisposed(stacked[1]);
        Assert.Equal(2f, stacked[0].AsReadOnlySpan<float>()[0]);

        weights[Second] = half;
        quantizer.LoadWeights(weights, "quantizer");
        AssertDisposed(stacked[0]);
        Tensor[] current = [.. quantizer.EnumerateWeights()];
        Assert.Same(borrowed, current[0]);
        Assert.Equal(7f, current[1].AsReadOnlySpan<float>()[0]);
        quantizer.Dispose();
        AssertDisposed(current[1]);
        Assert.Equal(7f, borrowed.AsReadOnlySpan<float>()[0]);
        Assert.Equal(2f, table.AsReadOnlySpan<float>()[0]);
        Assert.Equal(original, half.AsReadOnlySpan<ushort>()[0]);
    }

    private static void AssertDisposed(Tensor tensor) =>
        Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsReadOnlySpan<float>()[0]; });
}
