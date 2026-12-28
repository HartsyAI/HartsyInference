using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The HunyuanVideo-1.5 causal VAE on a tiny random checkpoint (channels 4·8·16·32·32, latent 2, 16× spatial, 4× temporal, two resnets per
/// level) against <c>tests/python-reference/movieroll_reference/dump_hy15_vae_tiny.py</c>, which runs MovieRoll's own Encoder and Decoder. The
/// per-stage tests check each DCAE resampler (main path plus shortcut) and each mid attention in isolation, so a failure names its branch.
/// This pins the DCAE index maps, the RMS norm, the frame-causal mid attention and the strict loader. It is not parity with real weights.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class HunyuanVideo15VaeTests
{
    private const float Tolerance = 1e-4f;
    private const float StageTolerance = 1e-5f;
    private static readonly int[] BlockOut = [4, 8, 16, 32, 32];

    private static HunyuanVideo15VaeConfig TinyConfig() => new()
    {
        LatentChannels = 2,
        BlockOutChannels = BlockOut,
        LayersPerBlock = 2,
        SpatialCompression = 16,
        TemporalCompression = 4,
        ScalingFactor = 1f,
    };

    [Fact]
    public void EncodeMomentsMatchTheReference()
    {
        using Fixture fixture = new();
        using Tensor moments = fixture.Vae.EncodeMoments(fixture.Backend, fixture.Reference("input"));
        AssertClose(fixture.Reference("moments"), moments, "video moments", Tolerance);
    }

    [Theory]
    [InlineData(4, 16, 32)]
    [InlineData(5, 20, 32)]
    [InlineData(5, 16, 24)]
    [InlineData(5, 16, 33)]
    public void EncodeRejectsAClipThatIsNotATemporalAndSpatialMultiple(int frames, int height, int width)
    {
        using Fixture fixture = new();
        using Tensor video = HunyuanVideo15VaeShuffle.Alloc(3, frames, height, width);
        Assert.Throws<ArgumentException>(() => fixture.Vae.EncodeMoments(fixture.Backend, video));
    }

    [Theory]
    [InlineData(true, 3, 4)]
    [InlineData(true, 4, 3)]
    [InlineData(false, 3, 4)]
    [InlineData(false, 4, 3)]
    public void ShuffleRefusesOddSpatialSizes(bool temporal, int height, int width)
    {
        using Fixture fixture = new();
        using Tensor h = HunyuanVideo15VaeShuffle.Alloc(temporal ? 2 : 1, 3, height, width);
        using Tensor x = HunyuanVideo15VaeShuffle.Alloc(4, 3, height, width);
        Assert.Throws<ArgumentException>(() => HunyuanVideo15VaeShuffle.PackDownsample(fixture.Backend, h, temporal ? 16 : 4, temporal));
        Assert.Throws<ArgumentException>(() => HunyuanVideo15VaeShuffle.DownsampleShortcut(fixture.Backend, x, 4, temporal));
    }

    [Fact]
    public void AllocRefusesAnElementCountThatCannotBeIndexed()
    {
        Assert.Throws<ArgumentException>(() => HunyuanVideo15VaeShuffle.Alloc(256, 2048, 1024, 1024));
    }

    [Fact]
    public void EncodeMeanIsTheFirstLatentHalfOfTheMoments()
    {
        using Fixture fixture = new();
        using Tensor mean = fixture.Vae.EncodeMean(fixture.Backend, fixture.Reference("input"));
        AssertClose(fixture.Reference("mean"), mean, "video mean", Tolerance);
    }

    [Fact]
    public void DecodeMatchesTheReference()
    {
        using Fixture fixture = new();
        using Tensor decoded = fixture.Vae.Decode(fixture.Backend, fixture.Reference("mean"));
        AssertClose(fixture.Reference("decoded"), decoded, "video decode", Tolerance);
    }

    /// <summary>The chunked (T-cache streaming) decode equals the whole-clip decode on the tiny VAE: five latent frames, so the chunks split the first frame's
    /// special upsample, the convs' left context (replicate-padded while the stream is short), and the mid attention's history, at every chunk size.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void ChunkedDecodeEqualsTheWholeClipDecode(int chunkFrames)
    {
        using Fixture fixture = new();
        using Tensor latent = TorchCompatibleNoise.Randn(new TensorShape([1L, 2, 5, 2, 3]), 11);
        using Tensor whole = fixture.Vae.Decode(fixture.Backend, latent);
        using Tensor chunked = fixture.Vae.Decode(fixture.Backend, latent, chunkFrames);
        Assert.Equal(whole.Shape, chunked.Shape);
        Assert.Equal(4 * (5 - 1) + 1, (int)whole.Shape[2]);
        AssertClose(whole, chunked, $"chunked decode, {chunkFrames} latent frame(s) per chunk", 1e-5f);
    }

    [Fact]
    public void DecodeReplacesEachTailAtLastUseAndNeverStagesTheFinalChunk()
    {
        using Fixture fixture = new();
        using Tensor latent = TorchCompatibleNoise.Randn(new TensorShape([1L, 2, 3, 2, 3]), 11);
        IBackend backend = TailObserver.Wrap(fixture.Backend, out TailObserver watch);
        using Tensor actual = fixture.Vae.Decode(backend, latent, chunkFrames: 1);
        int layers = fixture.CausalDecoderConvs;
        Assert.True(layers > 1);
        Assert.Equal(layers * 2, watch.Pins.Count);
        Assert.Equal(layers + 1, watch.Peak);
        // The second pass still has to replicate a short tail. Only the third
        // pass can feed the pinned tail directly to BuildPaddedFrames.
        Assert.Equal(layers, watch.Borrowed);
        watch.AssertReleased();
        using Tensor whole = fixture.Vae.Decode(fixture.Backend, latent);
        AssertClose(whole, actual, "one-pass tail replacement", 1e-5f);
    }

    [Theory]
    [InlineData(nameof(IBackend.PinActivation))]
    [InlineData(nameof(IBackend.UnpinActivation))]
    public void FailedTailReplacementReleasesBothGenerations(string operation)
    {
        using Fixture fixture = new();
        using Tensor latent = TorchCompatibleNoise.Randn(new TensorShape([1L, 2, 3, 2, 3]), 17);
        IBackend backend = TailObserver.Wrap(fixture.Backend, out TailObserver watch);
        watch.FailOn = operation;
        watch.FailAtPin = fixture.CausalDecoderConvs + 1;
        InjectedTensorFault error = Assert.Throws<InjectedTensorFault>(() => fixture.Vae.Decode(backend, latent, chunkFrames: 1));
        Assert.Equal(operation, error.Message);
        watch.AssertReleased();
        using Tensor retry = fixture.Vae.Decode(fixture.Backend, latent, chunkFrames: 1);
        Assert.Equal(9, retry.Shape[2]);
    }

    [Fact]
    public void HistoryReleasesNewKeysWhenValueAllocationFails()
    {
        using CpuBackend cpu = new();
        using HunyuanVideo15VaeShuffle.AttentionHistory history = new();
        using Tensor chunk = TorchCompatibleNoise.Randn(new TensorShape([1L, 1, 2, 8]), 17);
        using TensorFaultProbe probe = new() { FailAtEvent = 2 };
        Assert.Throws<InjectedTensorFault>(() => history.Append(cpu, chunk, chunk, frames: 1, hw: 2, c: 8));
        Assert.Single(probe.Created);
        Assert.Empty(probe.Leaks());
        Assert.Null(history.Keys);
        Assert.Null(history.Values);
        Assert.Equal(0, history.Frames);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void HistoryFailureReleasesOnlyTheUncommittedPair(int scatter)
    {
        using CpuBackend cpu = new();
        using HunyuanVideo15VaeShuffle.AttentionHistory history = new();
        using Tensor keys = TorchCompatibleNoise.Randn(new TensorShape([1L, 1, 2, 8]), 17);
        using Tensor values = TorchCompatibleNoise.Randn(keys.Shape, 29);
        history.Append(cpu, keys, values, frames: 1, hw: 2, c: 8);
        Tensor firstKeys = history.Keys!, firstValues = history.Values!;
        IBackend proxy = DispatchProxy.Create<IBackend, ConvPixelHeadFaultTests.FailingOperation>();
        ConvPixelHeadFaultTests.FailingOperation fault = (ConvPixelHeadFaultTests.FailingOperation)proxy;
        (fault.Inner, fault.FailAt) = (cpu, scatter);
        using (TensorFaultProbe probe = new())
        {
            InjectedTensorFault error = Assert.Throws<InjectedTensorFault>(() => history.Append(proxy, keys, values, 1, 2, 8));
            Assert.Equal(nameof(IBackend.CopyStrided), error.Message);
            Assert.Equal(2, probe.Created.Count);
            Assert.Empty(probe.Leaks());
        }
        Assert.Equal(1, history.Frames);
        Assert.Same(firstKeys, history.Keys);
        Assert.Same(firstValues, history.Values);
        AssertClose(keys, firstKeys, "old keys", 0f);
        AssertClose(values, firstValues, "old values", 0f);
        history.Append(cpu, keys, values, 1, 2, 8);
        Assert.Equal(2, history.Frames);
        Assert.Equal(0, firstKeys.OwnedHostBytes);
        Assert.Equal(0, firstValues.OwnedHostBytes);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void FailedResidualPinReleasesTheCurrentActivationAndConvolutionInputs(int pin)
    {
        using Fixture fixture = new();
        using Tensor latent = TorchCompatibleNoise.Randn(new TensorShape([1L, 2, 2, 2, 3]), 17);
        // Keep the lazy tap weights outside the scope that tracks request-owned activations.
        fixture.Vae.Decode(fixture.Backend, latent, chunkFrames: 1).Dispose();
        IBackend backend = TailObserver.Wrap(fixture.Backend, out TailObserver watch);
        watch.FailOn = nameof(IBackend.PinActivation);
        watch.FailAtPin = pin;
        using TensorFaultProbe probe = new();
        Assert.Throws<InjectedTensorFault>(() => fixture.Vae.Decode(backend, latent, chunkFrames: 1));
        Assert.Equal(pin, watch.Pins.Count);
        watch.AssertReleased();
        Assert.Empty(probe.Leaks());
    }

    [Fact]
    public void DecodeCannotReplayAnIncompleteDiscardedOrFinalPass()
    {
        using CpuBackend backend = new();
        using CausalStreamCache cache = CausalStreamCache.ForDecode(backend, frameAxis: 2, passes: 1);
        cache.BeginPass();
        Assert.Throws<InvalidOperationException>(cache.BeginPass);
        cache.Commit();
        Assert.Throws<InvalidOperationException>(cache.BeginPass);
        using CausalStreamCache aborted = CausalStreamCache.ForDecode(backend, frameAxis: 2, passes: 2);
        aborted.BeginPass();
        aborted.Discard();
        Assert.Throws<ObjectDisposedException>(aborted.BeginPass);
    }

    [Fact]
    public void ChunkFramesForKeepsTheLastLevelActivationUnderTheBudget()
    {
        using HunyuanVideo15Vae vae = new();
        int chunk = vae.ChunkFramesFor(latentHeight: 30, latentWidth: 54, maxActivationBytes: 1L << 30);
        // The default VAE: 128 channels, 4 pixel frames per latent frame, 480x864 pixels, 4 bytes.
        long perFrame = 128L * 4 * (30 * 16) * (54 * 16) * 4;
        Assert.Equal((int)((1L << 30) / perFrame), Math.Max(1, chunk));
        Assert.Equal(1, vae.ChunkFramesFor(30, 54, 1));
    }

    [Fact]
    public void SingleFrameImageEncodeAndDecodeMatchTheReference()
    {
        using Fixture fixture = new();
        using Tensor moments = fixture.Vae.EncodeMoments(fixture.Backend, fixture.Reference("image_input"));
        AssertClose(fixture.Reference("image_moments"), moments, "image moments", Tolerance);
        using Tensor mean = fixture.Vae.EncodeMean(fixture.Backend, fixture.Reference("image_input"));
        using Tensor decoded = fixture.Vae.Decode(fixture.Backend, mean);
        AssertClose(fixture.Reference("image_decoded"), decoded, "image decode", Tolerance);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void EncoderDownsampleStageMatchesTheReference(int level)
    {
        using Fixture fixture = new();
        HunyuanVideo15VaeConfig config = TinyConfig();
        int cout = BlockOut[level + 1];
        bool temporal = config.EncoderTemporalDownsample(level);
        string stage = $"stage.enc.down.{level}.downsample";
        using Tensor main = HunyuanVideo15VaeShuffle.PackDownsample(fixture.Backend, fixture.Reference($"{stage}.h"), cout, temporal);
        using Tensor shortcut = HunyuanVideo15VaeShuffle.DownsampleShortcut(fixture.Backend, fixture.Reference($"{stage}.x"), cout, temporal);
        using Tensor sum = fixture.Add(main, shortcut);
        AssertClose(fixture.Reference($"{stage}.out"), sum, $"encoder downsample level {level} (temporal={temporal})", StageTolerance);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void DecoderUpsampleStageMatchesTheReference(int level)
    {
        using Fixture fixture = new();
        HunyuanVideo15VaeConfig config = TinyConfig();
        int[] reversed = Enumerable.Reverse(BlockOut).ToArray();
        int cout = reversed[level + 1];
        bool temporal = config.DecoderTemporalUpsample(level);
        string stage = $"stage.dec.up.{level}.upsample";
        using Tensor main = HunyuanVideo15VaeShuffle.UnpackUpsample(fixture.Backend, fixture.Reference($"{stage}.h"), cout, temporal);
        using Tensor shortcut = HunyuanVideo15VaeShuffle.UpsampleShortcut(fixture.Backend, fixture.Reference($"{stage}.x"), cout, temporal);
        using Tensor sum = fixture.Add(main, shortcut);
        AssertClose(fixture.Reference($"{stage}.out"), sum, $"decoder upsample level {level} (temporal={temporal})", StageTolerance);
    }

    [Fact]
    public void EncoderMidAttentionMatchesTheReference()
    {
        using Fixture fixture = new();
        HunyuanVideo15VaeWeights weights = new(fixture.Weights);
        HunyuanVideo15VaeMidAttention attention = new(weights, "encoder.mid.attn_1", 1e-12f);
        using Tensor output = attention.Forward(fixture.Backend, fixture.Reference("stage.enc.mid.attn_1.in"));
        AssertClose(fixture.Reference("stage.enc.mid.attn_1.out"), output, "encoder mid attention", StageTolerance);
    }

    [Fact]
    public void DecoderMidAttentionMatchesTheReference()
    {
        using Fixture fixture = new();
        HunyuanVideo15VaeWeights weights = new(fixture.Weights);
        HunyuanVideo15VaeMidAttention attention = new(weights, "decoder.mid.attn_1", 1e-12f);
        using Tensor output = attention.Forward(fixture.Backend, fixture.Reference("stage.dec.mid.attn_1.in"));
        AssertClose(fixture.Reference("stage.dec.mid.attn_1.out"), output, "decoder mid attention", StageTolerance);
    }

    [Fact]
    public void DefaultConfigPlacesTemporalResamplersOnTheLastTwoSpatialLevels()
    {
        HunyuanVideo15VaeConfig config = HunyuanVideo15VaeConfig.Default;
        Assert.Equal([false, false, true, true, false], Enumerable.Range(0, 5).Select(config.EncoderTemporalDownsample).ToArray());
        Assert.Equal([true, true, false, false, false], Enumerable.Range(0, 5).Select(config.DecoderTemporalUpsample).ToArray());
        Assert.Equal([true, true, true, true, false], Enumerable.Range(0, 5).Select(config.EncoderSpatialDownsample).ToArray());
    }

    [Fact]
    public void ConfigRejectsASpatialFactorThatDisagreesWithTheLevelCount()
    {
        HunyuanVideo15VaeConfig config = TinyConfig() with { SpatialCompression = 8 };
        Assert.Throws<ArgumentException>(() => new HunyuanVideo15Vae(config));
    }

    [Fact]
    public void LoadRejectsAMissingTensor()
    {
        using Fixture fixture = new();
        Dictionary<string, Tensor> weights = new(fixture.Weights);
        weights.Remove("decoder.conv_out.conv.bias");
        HunyuanVideo15Vae vae = new(TinyConfig());
        Assert.Throws<KeyNotFoundException>(() => vae.LoadWeights(weights));
    }

    [Fact]
    public void LoadRejectsATensorTheLayersDoNotRead()
    {
        using Fixture fixture = new();
        Dictionary<string, Tensor> weights = new(fixture.Weights)
        {
            ["encoder.unused.weight"] = new Tensor(new TensorShape(1), DType.F32),
        };
        HunyuanVideo15Vae vae = new(TinyConfig());
        Assert.Throws<InvalidDataException>(() => vae.LoadWeights(weights));
    }

    [Theory]
    [InlineData(4, 2, 3)]
    [InlineData(512, 21, 1560)]
    public void FrameAttentionGuardAcceptsAClipInsideTheIndexableLimit(int c, int t, int hw)
    {
        HunyuanVideo15VaeShuffle.RequireFrameAttention(c, t, hw);
    }

    [Theory]
    [InlineData(4, 2, 50000)]
    [InlineData(4, 1100000000, 2)]
    public void FrameAttentionGuardRefusesAScoreBlockBeyondTheIndexableLimit(int c, int t, int hw)
    {
        Assert.Throws<ArgumentException>(() => HunyuanVideo15VaeShuffle.RequireFrameAttention(c, t, hw));
    }

    private static void AssertClose(Tensor expected, Tensor actual, string label, float tolerance)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>();
        ReadOnlySpan<float> a = actual.AsReadOnlySpan<float>();
        float max = 0f;
        for (int i = 0; i < e.Length; i++) max = Math.Max(max, Math.Abs(e[i] - a[i]));
        Assert.NotEqual(0, e.Length);
        Assert.True(max <= tolerance, $"{label}: max abs error {max:E3} exceeds {tolerance:E0}.");
    }

    /// <summary>Keep every tail reachable so finalization cannot hide a failed transfer or release.</summary>
    public class TailObserver : DispatchProxy
    {
        private readonly HashSet<Tensor> _live = new(ReferenceEqualityComparer.Instance);
        private IBackend _cpu = null!;
        internal List<Tensor> Pins { get; } = [];
        internal int Peak { get; private set; }
        internal int Borrowed { get; private set; }
        internal string? FailOn { get; set; }
        internal int FailAtPin { get; set; }

        internal static IBackend Wrap(IBackend cpu, out TailObserver observer)
        {
            IBackend intercept = Create<IBackend, TailObserver>();
            observer = (TailObserver)intercept;
            observer._cpu = cpu;
            HashSet<string> methods = [nameof(IBackend.PinActivation), nameof(IBackend.UnpinActivation), nameof(IBackend.BuildPaddedFrames)];
            return ForwardingBackend.Create(cpu, intercept: intercept, intercepted: methods);
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            string op = targetMethod!.Name;
            if (op == nameof(IBackend.BuildPaddedFrames))
            {
                if (args![2] is Tensor history && _live.Contains(history)) Borrowed++;
                return targetMethod.Invoke(_cpu, args);
            }
            Tensor tail = (Tensor)args![0]!;
            bool pin = op == nameof(IBackend.PinActivation);
            if (pin) Pins.Add(tail);
            if (FailOn == op && Pins.Count == FailAtPin)
            {
                FailOn = null;
                throw new InjectedTensorFault(op);
            }
            Assert.True(pin ? _live.Add(tail) : _live.Remove(tail));
            Peak = Math.Max(Peak, _live.Count);
            return null;
        }

        internal void AssertReleased()
        {
            Assert.Empty(_live);
            Assert.All(Pins, static tensor => Assert.Equal(0, tensor.OwnedHostBytes));
        }
    }

    private sealed class Fixture : IDisposable
    {
        public Fixture()
        {
            Loader = new SafeTensorsLoader();
            Loader.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "hy15_vae_tiny.safetensors"));
            Weights = Loader.GetAllTensors()
                .Where(pair => pair.Key.StartsWith("encoder.", StringComparison.Ordinal) || pair.Key.StartsWith("decoder.", StringComparison.Ordinal))
                .ToDictionary(pair => pair.Key, pair => pair.Value);
            Backend = new CpuBackend();
            Vae = new HunyuanVideo15Vae(TinyConfig());
            Vae.LoadWeights(Weights);
        }

        public SafeTensorsLoader Loader { get; }
        public Dictionary<string, Tensor> Weights { get; }
        public IBackend Backend { get; }
        public HunyuanVideo15Vae Vae { get; }
        public int CausalDecoderConvs => Weights.Count(pair => pair.Key.StartsWith("decoder.", StringComparison.Ordinal)
            && pair.Value.Shape.Rank == 5 && pair.Value.Shape[2] == 3);

        public Tensor Reference(string name) => Loader.GetTensor(name);

        public Tensor Add(Tensor a, Tensor b)
        {
            Tensor sum = new(a.Shape, DType.F32);
            Backend.Add(sum, a, b);
            return sum;
        }

        public void Dispose()
        {
            Vae.Dispose();
            Backend.Dispose();
            Loader.Dispose();
        }
    }
}
