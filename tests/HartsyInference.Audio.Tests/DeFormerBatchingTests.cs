using HartsyInference.Audio.Models.DeFormer;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests;

/// <summary>Checks row independence of the DeFormer bottleneck MLP at both release widths.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class DeFormerBatchingTests
{
    [Theory]
    [InlineData(512)]
    [InlineData(768)]
    public void FeedForwardMatchesAfterFrequencyBatching(int width)
    {
        const string name = "bottleneck.blocks.0.mlp";
        Random random = new(17);
        using CpuBackend backend = new();
        using Tensor embedding = new(new TensorShape(1, 1, 12, width), DType.F32);
        using Tensor scale = Sample(new(width), 0.1f, 1f);
        using Tensor shift = Sample(new(width), 0.1f);
        using Tensor expand = Sample(new(4 * width, width), 0.03f);
        using Tensor expandBias = Sample(new(4 * width), 0.01f);
        using Tensor project = Sample(new(width, 4 * width), 0.02f);
        using Tensor projectBias = Sample(new(width), 0.01f);
        DeFormerNetwork network = new(backend, new Dictionary<string, Tensor>
        {
            ["bottleneck.embed"] = embedding,
            [name + ".norm.weight"] = scale,
            [name + ".norm.bias"] = shift,
            [name + ".mlp.0.weight"] = expand,
            [name + ".mlp.0.bias"] = expandBias,
            [name + ".mlp.2.weight"] = project,
            [name + ".mlp.2.bias"] = projectBias,
        });

        using Tensor contiguous = Sample(new(12, width), 1f);
        float[] input = contiguous.AsReadOnlySpan<float>().ToArray();
        network.FeedForward(name, contiguous);

        // Two slots, two bins and three frames. Pack [slot, bin, time] as [time, slot, bin] with a short final batch.
        float[] restored = new float[input.Length];
        RunBatch([0, 3, 6, 9, 1, 4, 7, 10]);
        RunBatch([2, 5, 8, 11]);
        Assert.True(Array.TrueForAll(restored, float.IsFinite));
        Assert.False(input.AsSpan().SequenceEqual(restored));
        Assert.Equal(contiguous.AsReadOnlySpan<float>().ToArray(), restored);

        void RunBatch(ReadOnlySpan<int> order)
        {
            using Tensor batch = new(new TensorShape(order.Length, width), DType.F32);
            for (int i = 0; i < order.Length; i++)
                input.AsSpan(order[i] * width, width).CopyTo(batch.AsSpan<float>()[(i * width)..]);
            network.FeedForward(name, batch);
            for (int i = 0; i < order.Length; i++)
                batch.AsReadOnlySpan<float>().Slice(i * width, width).CopyTo(restored.AsSpan(order[i] * width));
        }

        Tensor Sample(TensorShape shape, float radius, float center = 0f)
        {
            Tensor tensor = new(shape, DType.F32);
            Span<float> values = tensor.AsSpan<float>();
            for (int i = 0; i < values.Length; i++)
                values[i] = center + radius * (2f * random.NextSingle() - 1f);
            return tensor;
        }
    }
}
