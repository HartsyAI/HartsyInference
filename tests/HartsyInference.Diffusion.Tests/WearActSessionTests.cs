using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Tests.Shared;
using Xunit;
using Session = HartsyInference.Diffusion.Models.Denoisers.WanVideoTransformer.WearActSession;

namespace HartsyInference.Diffusion.Tests;

[Collection(GlobalKnobStore.Name)]
public sealed class WearActSessionTests : IDisposable
{
    private readonly CpuBackend _backend = new();
    private readonly TinyWanCheckpoint _weights = new(48);
    private readonly Tensor _head = IrisZTestData.Random(new Random(1), 192, 256);
    private readonly Tensor _context = IrisZTestData.Random(new Random(2), 1, 3, 32);
    private readonly Tensor _garment = IrisZTestData.Random(new Random(3), 1, 48, 1, 2, 4);
    private readonly Tensor _source = IrisZTestData.Random(new Random(4), 1, 48, 2, 2, 4);
    private readonly WanVideoTransformer _model = new(new WanVideoConfig
    {
        NumHeads = 2, NumLayers = 2, FfnDim = 64, TextDim = 32, FreqDim = 32,
    });

    public WearActSessionTests()
    {
        Dictionary<string, Tensor> weights = new(_weights.Weights) { ["proj_out.weight"] = _head };
        weights.Remove("proj_out.bias");
        _model.LoadWeights(weights);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void RollingClipsPrimeOnceAndCommitEveryBlockAtBoundedCost()
    {
        int calls = 0;
        int forwards = 0;
        _model.BeforeBlockForward = i => Assert.Equal(calls++ % 2, i);
        using Session clip = new(_backend, _model, _context, _garment, 37, afterForward: () => forwards++);
        const int bytesPerFrame = 2 * 256 * 2 * sizeof(float) * 2;
        Assert.Equal(bytesPerFrame, clip.HistoryBytes);
        Assert.Equal(2, calls);
        Assert.Equal(1, forwards);
        using Tensor first = clip.Sample(_source, Draw, Draw);
        Assert.Equal(12, calls);
        Assert.Equal(6, forwards);
        for (int i = 1; i < 5; i++)
        {
            using Tensor output = clip.Sample(_source, Draw, Draw);
            Assert.Equal(12 + 6 * i, calls);
            Assert.Equal(6 + 3 * i, forwards);
            Assert.Equal((1 + Math.Min(6, 2 * (i + 1))) * bytesPerFrame, clip.HistoryBytes);
            Assert.All(output.AsReadOnlySpan<float>().ToArray(), value => Assert.True(float.IsFinite(value)));
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => clip.Sample(_source, Draw, Draw));
        using Session restart = new(_backend, _model, _context, _garment, 5);
        using Tensor again = restart.Sample(_source, Draw, Draw);
        Assert.True(first.AsReadOnlySpan<float>().SequenceEqual(again.AsReadOnlySpan<float>()));
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void ImageRespondsSeparatelyToGarmentsSourceAndText()
    {
        using Tensor refs = IrisZTestData.Random(new Random(5), 1, 48, 8, 2, 4);
        using Tensor other = IrisZTestData.Random(new Random(6), 1, 48, 1, 2, 4);
        using Tensor text = IrisZTestData.Random(new Random(7), 1, 3, 32);
        float[] baseline = Image(refs, other, _context);
        Assert.NotEqual(baseline, Image(_garment, other, _context));
        Assert.NotEqual(baseline, Image(refs, _garment, _context));
        Assert.NotEqual(baseline, Image(refs, other, text));

        float[] Image(Tensor garments, Tensor input, Tensor prompt)
        {
            using Session clip = new(_backend, _model, prompt, garments, 1);
            using Tensor result = clip.Sample(input, Draw, Draw);
            Assert.Equal(input.Shape, result.Shape);
            return result.AsReadOnlySpan<float>().ToArray();
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    [Trait("Category", "SyntheticSmoke")]
    public void FailedCommitInvalidatesTheClip(bool cancelled)
    {
        using CancellationTokenSource token = new();
        using Session clip = new(_backend, _model, _context, _garment, 6);
        int calls = 0;
        _model.BeforeBlockForward = _ =>
        {
            if (++calls == 10)
            {
                if (cancelled)
                    token.Cancel();
                else
                    throw new InvalidDataException();
            }
        };
        if (cancelled)
            Assert.Throws<OperationCanceledException>(() => clip.Sample(_source, Draw, Draw, token.Token));
        else
            Assert.Throws<InvalidDataException>(() => clip.Sample(_source, Draw, Draw));
        Assert.Equal(10, calls);
        Assert.Throws<ObjectDisposedException>(() => clip.Sample(_source, Draw, Draw));
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void RejectsBadGridsAndReentrantCallsBeforeDrawingNoise()
    {
        using Tensor wrong = IrisZTestData.Filled(0, 1, 48, 2, 4, 4);
        Assert.Throws<ArgumentException>(() => new Session(_backend, _model, _garment, _garment, 1));
        using Session clip = new(_backend, _model, _context, _garment, 6);
        using Tensor result = clip.Sample(_source, (x, token) =>
        {
            Assert.Throws<InvalidOperationException>(() => clip.Sample(_source, Draw, Draw));
            Assert.Throws<InvalidOperationException>(() => clip.Dispose());
            Draw(x, token);
        }, Draw);
        Assert.Throws<ArgumentException>(() => clip.Sample(wrong, (_, _) => throw new InvalidOperationException(), Draw));
    }

    private static void Draw(Tensor x, CancellationToken _) => x.AsSpan<float>().Fill(0.125f);

    public void Dispose()
    {
        _model.Dispose();
        _source.Dispose();
        _garment.Dispose();
        _context.Dispose();
        _head.Dispose();
        _weights.Dispose();
        _backend.Dispose();
    }
}
