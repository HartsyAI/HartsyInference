using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Diffusion.Schedulers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Streaming numerical fixtures from PixRenderer 573aeb68.</summary>
public sealed class PixRendererTests
{
    [Fact]
    public void StandardGridMatchesPublisher()
    {
        CheckGrid(false, [1, 0.9130435f, 0.7333333f, 0.14285713f, 0], [22.5159, 64.3525, 107.5245, 125.0344], [40, 81, 122, 126]);
    }

    [Fact]
    public void FastGridMatchesPublisher()
    {
        CheckGrid(true, [1, 0.8461538f, 0.2f, 0], [35.0351, 100.0614, 124.1518], [59, 120, 126]);
    }

    [Theory]
    [InlineData(0, 127, 1.0000004768371582f)]
    [InlineData(1000, 0, 1f)]
    public void StationaryTimeMatchesFloat32Endpoint(float time, int index, float mass)
    {
        float[] weights = new float[128];
        PixRendererSchedule.Coefficients(time, time, weights);
        Assert.Equal(1, weights[index]);
        Assert.Equal(mass, weights.Sum());
    }

    [Fact]
    public void InvalidIntervalsFailBeforeProjection()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => PixRendererSchedule.Coefficients(float.NaN, 0, new float[128]));
        Assert.Throws<ArgumentOutOfRangeException>(() => PixRendererSchedule.Coefficients(500, 600, new float[128]));
        Assert.Throws<ArgumentOutOfRangeException>(() => PixRendererSchedule.Coefficients(500, float.NaN, new float[128]));
        Assert.Throws<ArgumentException>(() => PixRendererSchedule.Coefficients(1000, 0, new float[127]));
    }

    [Theory]
    [InlineData(false, 0, 22.5159f)]
    [InlineData(false, 3, 125.0344f)]
    [InlineData(true, 1, 100.0614f)]
    public void VelocityCombinesBasisWeightsBiasesAndFrameModulation(bool fast, int step, float moment)
    {
        using CpuBackend backend = new();
        using Tensor basis = new(new TensorShape(128 * 8, 2), DType.F32);
        using Tensor bias = new(new TensorShape(128 * 8), DType.F32);
        using Tensor modulation = new(new TensorShape(1, 2, 2), DType.F32);
        using Tensor hidden = new(new TensorShape(2, 2), DType.F32);
        using Tensor embedding = new(new TensorShape(2, 2), DType.F32);
        hidden.AsSpan<float>().Clear();
        modulation.AsSpan<float>().Clear();
        embedding.AsSpan<float>().Clear();
        embedding.AsSpan<float>()[2] = 1;
        basis.AsSpan<float>().Clear();
        for (int i = 0; i < 128 * 8; i++)
        {
            basis.AsSpan<float>()[i * 2] = i / 8;
            bias.AsSpan<float>()[i] = i % 8;
        }
        using PixRendererIntervalHead head = new(backend, basis, bias, modulation, fast);
        using Tensor result = head.Velocity(backend, hidden, embedding, step, 1, 1);
        Assert.Equal(new TensorShape([1, 2, 2, 2, 2]), result.Shape);
        for (int i = 0; i < 16; i++)
        {
            float expected = (i % 4) * 2 + i / 8 + (i % 8 < 4 ? 0 : moment);
            Assert.InRange(Math.Abs(result.AsSpan<float>()[i] - expected), 0, 0.0001f);
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => head.Velocity(backend, hidden, embedding, -1, 1, 1));
        Assert.Throws<ArgumentException>(() => head.Velocity(backend, hidden, embedding, step, 2, 1));
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void CacheIsolatesStructureAndReplacesNoisyVideoAcrossRingWrap(bool fast, bool offload)
    {
        using CpuBackend backend = new();
        using PixRendererMemory memory = new(backend, 2, 1, 1, fast, offload);
        Assert.Equal([0f], Push(PixRendererMemory.Segment.Reference, 0, 1));
        for (int block = 0; block < 6; block++)
        {
            int first = 1 + 3 * block;
            int count = block == 5 ? 1 : 3;
            float[] structure = Push(PixRendererMemory.Segment.Structure, first, count);
            if (fast && block == 3)
                Assert.Equal([0, 11, 12, 10], structure);
            else
                Assert.Equal(new float[] { 0 }.Concat(Enumerable.Range(first, count).Select(i => (float)i)), structure);
            Push(PixRendererMemory.Segment.Noisy, first + 300, count);
            float[] actual = Push(PixRendererMemory.Segment.Noisy, first + 100, count);
            if (block == 4 && fast)
                Assert.Equal([0, 1, 201, 2, 202, 3, 203, 11, 211, 12, 212, 13, 113, 14, 114, 15, 115, 9, 209, 10, 210], actual);
            if (block == 5)
            {
                float[] expected = fast
                    ? [0, 1, 201, 2, 202, 3, 203, 12, 212, 13, 213, 14, 214, 15, 215, 16, 116]
                    : [0, 1, 2, 3, 201, 202, 203, 16, 116, 7, 8, 9, 207, 208, 209, 10, 11, 12, 210, 211, 212, 13, 14, 15, 213, 214, 215];
                Assert.Equal(expected, actual);
            }
            Push(PixRendererMemory.Segment.Clean, first + 200, count);
        }
        Assert.Throws<InvalidOperationException>(() => memory.Begin(PixRendererMemory.Segment.Structure, 3));

        float[] Push(PixRendererMemory.Segment phase, int start, int n)
        {
            memory.Begin(phase, n);
            float[]? result = null;
            for (int layer = 0; layer < 2; layer++)
            {
                Tensor k = new(new TensorShape(n, 1), DType.F32);
                Tensor v = new(k.Shape, DType.F32);
                for (int i = 0; i < n; i++)
                {
                    k.AsSpan<float>()[i] = start + i + layer * 500;
                    v.AsSpan<float>()[i] = -k.AsSpan<float>()[i];
                }
                (Tensor keys, Tensor values) = memory.Rewrite(backend, k, v);
                using (keys)
                using (values)
                {
                    float[] data = keys.AsSpan<float>().ToArray();
                    Assert.Equal(data.Select(f => -f), values.AsSpan<float>().ToArray());
                    if (result is null)
                        result = data;
                    else
                        Assert.Equal(result.Select(f => f + 500), data);
                }
            }
            return result!;
        }
    }

    [Theory]
    [InlineData(false, 3)]
    [InlineData(true, 0)]
    public void TwoBlocksUseSeparateStructureAndVideoPasses(bool fast, int role)
    {
        using CpuBackend backend = new();
        using TinyWanCheckpoint checkpoint = new();
        Random random = new(42);
        const int dim = TinyWanCheckpoint.Inner;
        const int channels = TinyWanCheckpoint.Channels;
        const int maps = 128 * 4 * channels;
        checkpoint.Weights.Add("role_embedding.weight", IrisZTestData.Random(random, [6, dim]));
        checkpoint.Weights.Add("proj_out.basis_proj.weight", IrisZTestData.Random(random, [maps, dim]));
        checkpoint.Weights.Add("proj_out.basis_proj.bias", IrisZTestData.Random(random, [maps]));
        using WanVideoTransformer model = new(new WanVideoConfig
        {
            NumHeads = TinyWanCheckpoint.Heads,
            HeadDim = TinyWanCheckpoint.HeadDim,
            InChannels = channels,
            OutChannels = channels,
            TextDim = TinyWanCheckpoint.TextDim,
            FreqDim = TinyWanCheckpoint.FreqDim,
            FfnDim = TinyWanCheckpoint.Ffn,
            NumLayers = TinyWanCheckpoint.Layers,
        });
        model.LoadBackbone(checkpoint.Weights);
        int passes = 0;
        model.BeforeBlockForward = i => passes += i == 0 ? 1 : 0;
        using Tensor text = IrisZTestData.Random(random, [3, TinyWanCheckpoint.TextDim]);
        using Tensor image = IrisZTestData.Random(random, [1, channels, 1, 4, 6]);
        using Tensor motion = IrisZTestData.Random(random, [1, channels, 3, 4, 6]);
        using Tensor noise = IrisZTestData.Random(random, [1, channels, 3, 4, 6]);
        using WanVideoTransformer.PixRendererSession stream = new(model, backend, checkpoint.Weights, text, 2, 3, fast, fast);
        stream.Prime(image, role, default);
        using Tensor first = stream.Render(motion, noise, 0, true, default);
        Assert.Equal(6, passes);
        using Tensor last = stream.Render(image, image, 0, false, default);
        Assert.Equal(fast ? 11 : 12, passes);
        Assert.Equal(new TensorShape(18, dim), first.Shape);
        Assert.Equal(new TensorShape(6, dim), last.Shape);
        Assert.All(last.AsSpan<float>().ToArray(), f => Assert.True(float.IsFinite(f)));
        Assert.Contains(last.AsSpan<float>().ToArray(), f => Math.Abs(f) > 1e-5f);
        Assert.Throws<InvalidOperationException>(() => stream.Render(image, image, 0, true, default));
    }

    private static void CheckGrid(bool fast, float[] expected, double[] moments, int[] peaks)
    {
        float[] grid = PixRendererSchedule.Times(fast);
        Assert.Equal(expected, grid);
        float[] weights = new float[128];
        for (int i = 0; i < moments.Length; i++)
        {
            PixRendererSchedule.Coefficients((float)(grid[i] * 1000.0), (float)(grid[i + 1] * 1000.0), weights);
            Assert.All(weights, x => Assert.InRange(x, 0, 1));
            Assert.InRange(weights.Sum(x => (double)x), 0.9999999, 1.0000001);
            Assert.Equal(peaks[i], Array.IndexOf(weights, weights.Max()));
            double moment = weights.Select((x, index) => index * (double)x).Sum();
            Assert.InRange(Math.Abs(moment - moments[i]), 0, 0.00007);
        }
    }
}
