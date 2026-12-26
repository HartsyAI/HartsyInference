using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Tests.Shared;
using Xunit;
using Session = HartsyInference.Diffusion.Models.Denoisers.WanVideoTransformer.LoxiVideoSession;

namespace HartsyInference.Diffusion.Tests;

[Collection(GlobalKnobStore.Name)]
public sealed partial class LoxiVideoSessionTests : IDisposable
{
    private readonly CpuBackend _backend = new();
    private readonly TinyWanCheckpoint _weights = new(16);
    private readonly Tensor _head = IrisZTestData.Random(new Random(19), 64, 256);
    private readonly Tensor _context = IrisZTestData.Random(new Random(20), 1, 3, 32);
    private readonly Tensor _reference = IrisZTestData.Random(new Random(21), 1, 16, 1, 4, 8);
    private readonly Tensor _driving = IrisZTestData.Random(new Random(22), 1, 16, 2, 4, 8);
    private readonly WanVideoTransformer _high;
    private readonly WanVideoTransformer _low;

    public LoxiVideoSessionTests()
    {
        WanVideoConfig config = WanVideoConfig.T2V_1_3B with
        {
            NumHeads = 2, NumLayers = 2, FfnDim = 64, TextDim = 32, FreqDim = 32,
        };
        Dictionary<string, Tensor> high = new(_weights.Weights) { ["proj_out.weight"] = _head };
        high.Remove("proj_out.bias");
        Dictionary<string, Tensor> low = new(high);
        foreach ((string key, Tensor value) in high)
        {
            if (key.StartsWith("blocks.0.", StringComparison.Ordinal))
                low["blocks.1." + key[9..]] = value;
            else if (key.StartsWith("blocks.1.", StringComparison.Ordinal))
                low["blocks.0." + key[9..]] = value;
        }
        _high = new WanVideoTransformer(config);
        _low = new WanVideoTransformer(config);
        _high.LoadWeights(high);
        _low.LoadWeights(low);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void FirstChunkMatchesTheUncachedWanContextPathWithExplicitPadding()
    {
        using Tensor padded = IrisZTestData.Filled(0, 8, 32);
        _context.AsReadOnlySpan<float>().CopyTo(padded.AsSpan<float>());
        using Tensor latent = IrisZTestData.Filled(0.125f, 1, 16, 2, 4, 8);
        float[] times = [1000f, 937.5f, 833.3333f, 625f, 0f];
        for (int i = 0; i < 4; i++)
        {
            WanVideoTransformer model = i < 2 ? _high : _low;
            using Tensor velocity = model.ForwardInContext(_backend, latent, padded, times[i],
                [new WanContextLatent(_reference, 2), new WanContextLatent(_driving, 1)]);
            float next = times[i + 1] / 1000f;
            Span<float> x = latent.AsSpan<float>();
            for (int j = 0; j < x.Length; j++)
            {
                float clean = x[j] - times[i] / 1000f * velocity.AsReadOnlySpan<float>()[j];
                x[j] = (1 - next) * clean + next * 0.125f;
            }
        }

        using Session clip = Open();
        using Tensor actual = clip.Sample(_reference, _driving, Draw);
        // The uncached Wan path orders generated tokens before the reference, changing attention reduction order.
        float peak = 0;
        for (int i = 0; i < latent.ElementCount; i++)
            peak = Math.Max(peak, Math.Abs(latent.AsReadOnlySpan<float>()[i] - actual.AsReadOnlySpan<float>()[i]));
        Assert.InRange(peak, 0, 1e-4f);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void RolloverUsesEveryLayerAndKeepsSeparateClipsIndependent()
    {
        int high = 0, low = 0;
        _high.BeforeBlockForward = _ => high++;
        _low.BeforeBlockForward = _ => low++;
        using Session clip = Open();
        Assert.Equal(LoxiAttentionCache.RetainedBytes(_high.Config, 8, 0, DType.F32), clip.HistoryBytes);
        using Tensor first = clip.Sample(_reference, _driving, Draw);
        Assert.Equal(LoxiAttentionCache.RetainedBytes(_high.Config, 8, 1, DType.F32), clip.HistoryBytes);
        const long pairBytes = 2 * 8 * 256 * sizeof(float);
        for (int start = 2; start <= 9; start++)
        {
            Assert.Equal(start, clip.Start);
            using Tensor next = clip.Sample(null, _reference, Draw);
            Assert.Equal(2 * (8 + 2 * Math.Min(4, start)) * pairBytes, clip.HistoryBytes);
            Assert.Equal(LoxiAttentionCache.RetainedBytes(_high.Config, 8, start, DType.F32), clip.HistoryBytes);
            Assert.Equal(LoxiAttentionCache.RetainedBytes(_high.Config, 8, start, DType.F16), clip.HistoryBytes / 2);
            Assert.Equal(4 * start, high);
            Assert.Equal(high, low);
        }
        using Session other = Open();
        Assert.Equal(0, other.HistoryBytes);
        using Tensor second = other.Sample(_reference, _driving, Draw);
        Assert.True(first.AsReadOnlySpan<float>().SequenceEqual(second.AsReadOnlySpan<float>()));
        Assert.Equal(10, clip.Start);
        Assert.Equal(2, other.Start);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    [Trait("Category", "SyntheticSmoke")]
    public void APartialSecondPassReleasesAllLayersAndRetiresOnlyThisClip(bool cancel)
    {
        // Each Wan block lazily owns a constant ones row for the lifetime of the expert.
        using (Session warm = Open())
        using (Tensor first = warm.Sample(_reference, _driving, Draw))
            Assert.Equal(_driving.Shape, first.Shape);

        using CancellationTokenSource source = new();
        using TensorFaultProbe probe = new();
        using Session clip = Open();
        int calls = 0;
        _high.BeforeBlockForward = _ =>
        {
            if (++calls != 4)
                return;
            Assert.True(clip.HistoryBytes > 0);
            if (cancel)
                source.Cancel();
            else
                throw new InvalidDataException("Block load failed.");
        };
        if (cancel)
            Assert.Throws<OperationCanceledException>(() => clip.Sample(_reference, _driving, Draw, source.Token));
        else
            Assert.Throws<InvalidDataException>(() => clip.Sample(_reference, _driving, Draw));
        Assert.Equal(0, clip.HistoryBytes);
        Assert.Throws<ObjectDisposedException>(() => clip.Sample(_reference, _driving, Draw));
        List<string> leaks = probe.Leaks();
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
    }

    [Fact]
    public void RejectsBadConditioningAndGridBeforeDrawingNoise()
    {
        using Tensor shortRow = new(new TensorShape(3, 31), DType.F32);
        Assert.Throws<ArgumentException>(() => new Session(_backend, _high, _low, shortRow, 8, 4, 8));
        Assert.Throws<ArgumentException>(() => new Session(_backend, _high, _low, _context, 2, 4, 8));
        Assert.Throws<ArgumentException>(() => new Session(_backend, _high, _low, _context, 8, 3, 8));
        Assert.Throws<ArgumentException>(() => new Session(_backend, _high, _high, _context, 8, 4, 8));
        using Tensor changed = new(new TensorShape([1, 16, 2, 8, 4]), DType.F32);
        using Session clip = Open();
        Assert.Throws<ArgumentException>(() => clip.Sample(_reference, changed, (_, _) => throw new InvalidOperationException()));
    }

    private Session Open() => new(_backend, _high, _low, _context, 8, 4, 8);

    private static void Draw(Tensor tensor, CancellationToken _) => tensor.AsSpan<float>().Fill(0.125f);

    public void Dispose()
    {
        _high.Dispose();
        _low.Dispose();
        _reference.Dispose();
        _driving.Dispose();
        _context.Dispose();
        _head.Dispose();
        _weights.Dispose();
        _backend.Dispose();
    }
}
