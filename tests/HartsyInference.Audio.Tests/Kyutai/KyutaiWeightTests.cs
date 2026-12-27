using HartsyInference.Audio.Models.Codecs.Mimi;
using HartsyInference.Audio.Models.Kyutai;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Kyutai;

[CollectionDefinition(nameof(KyutaiWeightCounters), DisableParallelization = true)]
public sealed class KyutaiWeightCounters;

[Collection(nameof(KyutaiWeightCounters))]
public sealed class KyutaiWeightTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SplitsCopyOnlyTheirRowsAndNeverOwnTheSource(bool half)
    {
        using Tensor data = new(new TensorShape(3, 2), DType.F32);
        for (int i = 0; i < 6; i++) data.AsSpan<float>()[i] = i;
        using Tensor packed = data.CastTo(half ? DType.F16 : DType.F32);
        long before = Baseline();
        using (MoshiWeights weights = new())
        {
            Tensor projection = weights.Rows(packed, 1, 2, 2);
            Assert.Equal(new float[] { 2, 3, 4, 5 }, projection.AsReadOnlySpan<float>().ToArray());
            Assert.Equal(before + 4 * sizeof(float), NativeBuffer.LiveBytes);
            Assert.Throws<InvalidDataException>(() => weights.Rows(packed, 1, 2, 3));
            Tensor flattened = weights.Flatten(packed, 6);
            Assert.Equal(5f, flattened.AsReadOnlySpan<float>()[5]);
            Assert.Equal(before + 10 * sizeof(float), NativeBuffer.LiveBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(6 * (half ? 2 : 4), packed.AsReadOnlySpan<byte>().Length);
    }

    [Fact]
    public void InvalidLaterCodebookLeavesOnlyEarlierReconstructedEmbeddingsToRelease()
    {
        const string sem = "quantizer.semantic_residual_vector_quantizer.layers.0.codebook.";
        const string acoustic = "quantizer.acoustic_residual_vector_quantizer.layers.0.codebook.";
        using Tensor sum = new(new TensorShape(2, 2), DType.F16);
        using Tensor usage = new(new TensorShape(2), DType.F16);
        using Tensor shortSum = new(new TensorShape(1, 2), DType.F16);
        using Tensor shortUsage = new(new TensorShape(1), DType.F16);
        sum.AsSpan<Half>().Fill((Half)6);
        usage.AsSpan<Half>().Fill((Half)3);
        Dictionary<string, Tensor> table = new()
        {
            [sem + "embed_sum"] = sum, [sem + "cluster_usage"] = usage,
            [acoustic + "embed_sum"] = shortSum, [acoustic + "cluster_usage"] = shortUsage,
        };
        long before = Baseline();
        Mimi codec = new(new MimiConfig { AcousticCodebooks = 1, CodebookDim = 2 });
        Assert.Throws<InvalidDataException>(() => codec.LoadWeights(table, expectedCodebookSize: 2));
        using (Tensor embedding = Assert.Single(codec.EnumerateWeights(includePartialEncoder: true)))
        {
            Assert.Equal(2f, embedding.AsReadOnlySpan<float>()[0]);
            Assert.Equal(before + 4 * sizeof(float), NativeBuffer.LiveBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal((Half)6, sum.AsReadOnlySpan<Half>()[0]);
        Assert.Equal((Half)3, usage.AsReadOnlySpan<Half>()[0]);
    }

    private static long Baseline()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        return NativeBuffer.LiveBytes;
    }
}
