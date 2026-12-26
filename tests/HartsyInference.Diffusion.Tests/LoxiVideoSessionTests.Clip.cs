using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;
using Session = HartsyInference.Diffusion.Models.Denoisers.WanVideoTransformer.LoxiVideoSession;

namespace HartsyInference.Diffusion.Tests;

public sealed partial class LoxiVideoSessionTests
{
    [Theory]
    [InlineData(5, 5, 0)]
    [InlineData(6, 5, 1)]
    [InlineData(7, 5, 2)]
    [InlineData(8, 5, 3)]
    [InlineData(9, 9, 0)]
    [InlineData(int.MaxValue, int.MaxValue - 2, 2)]
    public void PlanOnlyConsumesCompleteGroups(int requested, int frames, int trailing)
        => Assert.Equal((frames, trailing), LoxiClipPipeline.Plan(requested));

    [Fact]
    public void ClipRejectsShortInputsAndInvalidReferenceBeforeAccessingModels()
    {
        LoxiClipPipeline pipe = new(_backend, new Wan21VaeEncoder(), new Wan21VaeDecoder(), _high, _low);
        using Tensor rgb = IrisZTestData.Filled(0, 1, 3, 1, 16, 16);
        using Tensor wrongGrid = IrisZTestData.Filled(0, 1, 3, 1, 16, 24);
        using Tensor wrongType = new(rgb.Shape, DType.BF16);
        void Run(Tensor image, int frames, CancellationToken cancel = default)
            => pipe.Run(image, _context, 8, frames, (_, _) => throw new InvalidOperationException(),
                (_, _) => throw new InvalidOperationException(), Draw, cancel);

        foreach (int frames in new[] { int.MinValue, 0, 1, 4 })
            Assert.Throws<ArgumentOutOfRangeException>(() => Run(rgb, frames));
        foreach (Tensor bad in new[] { wrongGrid, wrongType, _reference, _context })
            Assert.Throws<ArgumentException>(() => Run(bad, 5));
        Assert.Throws<OperationCanceledException>(() => Run(rgb, 5, new CancellationToken(true)));
    }

    [RealWeightsFact("HARTSY_WAN21_VAE")]
    [Trait("Category", "Integration")]
    public void StreamingMatchesWholeCodecAndRestartsAfterInterruptedOutput()
    {
        (Dictionary<string, Tensor> stored, CheckpointSource source) =
            LanceCheckpointConverter.LoadVae(Environment.GetEnvironmentVariable("HARTSY_WAN21_VAE")!);
        using (source)
        {
            Dictionary<string, Tensor> weights = VaePrecisionHelper.CastVaeWeights(stored, DType.F32);
            try
            {
                Wan21VaeEncoder encoder = new();
                Wan21VaeDecoder decoder = new();
                encoder.LoadWeights(weights);
                decoder.LoadWeights(weights);
                CheckStreaming(encoder, decoder);
            }
            finally
            {
                foreach (Tensor value in weights.Values)
                    value.Dispose();
            }
        }
    }

    private void CheckStreaming(Wan21VaeEncoder encoder, Wan21VaeDecoder decoder)
    {
        using Tensor rgb = IrisZTestData.Random(new Random(42), 1, 3, 9, 16, 16);
        using Tensor reference = Vae3dLayout.SliceFrames(rgb, 8, 1);
        using Tensor image = encoder.EncodeFrame(_backend, reference);
        using Tensor driving = encoder.Encode(_backend, rgb);
        using Tensor pair = Vae3dLayout.SliceFrames(driving, 0, 2);
        using Tensor last = Vae3dLayout.SliceFrames(driving, 2, 1);
        using Session session = new(_backend, _high, _low, _context, 8, 2, 2);
        using Tensor a = session.Sample(image, pair, Draw);
        using Tensor b = session.Sample(null, last, Draw);
        using Tensor generated = Vae3dLayout.ConcatFrames([a, b]);
        using Tensor expected = decoder.Decode(_backend, generated);

        LoxiClipPipeline pipe = new(_backend, encoder, decoder, _high, _low);
        List<(int Start, int Count)> reads = [];
        List<int> writes = [];
        Tensor Read(int start, int count)
        {
            reads.Add((start, count));
            return Vae3dLayout.SliceFrames(rgb, start, count);
        }
        void Compare(int start, Tensor actual)
        {
            writes.Add(start);
            using Tensor group = Vae3dLayout.SliceFrames(expected, start, start == 0 ? 1 : 4);
            Assert.Equal(group.Shape, actual.Shape);
            ReadOnlySpan<float> x = group.AsReadOnlySpan<float>();
            ReadOnlySpan<float> y = actual.AsReadOnlySpan<float>();
            for (int i = 0; i < x.Length; i++)
                Assert.InRange(MathF.Abs(x[i] - y[i]), 0f, 1e-5f);
        }

        using TensorFaultProbe probe = new();
        using CancellationTokenSource stop = new();
        Assert.Throws<OperationCanceledException>(() => pipe.Run(reference, _context, 8, 9, Read,
            (start, _) => { writes.Add(start); stop.Cancel(); }, Draw, stop.Token));
        Assert.Equal([0], writes);
        Assert.Equal([(0, 1), (1, 4)], reads);
        Assert.Throws<IOException>(() => pipe.Run(reference, _context, 8, 5, Read,
            (_, _) => throw new IOException("Sink closed."), Draw));
        Assert.Throws<ArgumentException>(() => pipe.Run(reference, _context, 8, 5,
            (_, _) => IrisZTestData.Filled(0, 1, 3, 1, 16, 32), Compare, Draw));

        reads.Clear();
        writes.Clear();
        Assert.Equal((9, 3), pipe.Run(reference, _context, 8, 12, Read, Compare, Draw));
        Assert.Equal([(0, 1), (1, 4), (5, 4)], reads);
        Assert.Equal([0, 1, 5], writes);
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }
}
