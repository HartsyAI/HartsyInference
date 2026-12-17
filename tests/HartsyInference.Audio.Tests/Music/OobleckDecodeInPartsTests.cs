using System.Collections.Concurrent;
using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>The decode in parts: the context each part needs for every real Oobleck structure, the stop between parts, the fall back to smaller parts when
/// the device refuses one, and the release of what a failed part held. Random weights in the real structures, so they run on a CPU in seconds.</summary>
public sealed class OobleckDecodeInPartsTests(ITestOutputHelper output) : IDisposable
{
    private readonly ConcurrentQueue<(LogLevel Level, string Message)> _lines = new();

    public void Dispose() => Logs.SetLogger((_, message) => Console.Error.WriteLine(message));

    private static OobleckConfig Structure(string name) => name switch
    {
        "Yue2" => OobleckConfig.Yue2 with { DecoderChannels = 2 },
        "AceStep15" => OobleckConfig.AceStep15 with { DecoderChannels = 2 },
        "StableAudioOpen" => OobleckConfig.StableAudioOpen with { DecoderChannels = 2 },
        "TwoStages" => TinyOobleck.ConfigWith(2),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    /// <summary>Eight stride-2 stages: a reach above the default halo of 16 frames.</summary>
    private static OobleckConfig Deep => new()
    {
        EncoderHiddenSize = 2,
        DownsamplingRatios = [2, 2, 2, 2, 2, 2, 2, 2],
        ChannelMultiples = [1, 1, 1, 1, 1, 1, 1, 1],
        DecoderChannels = 2,
        DecoderInputChannels = 3,
    };

    private static OobleckVae Load(OobleckConfig config, out Dictionary<string, Tensor> weights)
    {
        weights = TinyOobleck.StrongWeights(config);
        OobleckVae vae = new(config);
        vae.LoadWeights(weights);
        return vae;
    }

    /// <summary>Zeros with every channel of frame <paramref name="at"/> set to one.</summary>
    private static Tensor Impulse(OobleckConfig config, int frames, int at)
    {
        Tensor latent = new(new TensorShape(1, config.DecoderInputChannels, frames), DType.F32);
        Span<float> values = latent.AsSpan<float>();
        for (int channel = 0; channel < config.DecoderInputChannels; channel++) values[channel * frames + at] = 1f;
        return latent;
    }

    private static float MaxDifference(Tensor a, Tensor b)
    {
        Assert.Equal(a.Shape, b.Shape);
        float worst = 0f;
        ReadOnlySpan<float> x = a.AsReadOnlySpan<float>(), y = b.AsReadOnlySpan<float>();
        for (int i = 0; i < x.Length; i++) worst = MathF.Max(worst, MathF.Abs(x[i] - y[i]));
        return worst;
    }

    private static float Peak(Tensor tensor)
    {
        float peak = 0f;
        foreach (float value in tensor.AsReadOnlySpan<float>()) peak = MathF.Max(peak, MathF.Abs(value));
        return peak;
    }

    [Theory]
    [InlineData("Yue2")]
    [InlineData("AceStep15")]
    [InlineData("StableAudioOpen")]
    [InlineData("TwoStages")]
    public void PartsNeedExactlyTheReachOfContext(string name)
    {
        OobleckConfig config = Structure(name);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        int reach = config.DecodeReachFrames(), core = reach + 2, frames = 4 * core;
        float differenceAtReach = 0f, differenceBelow = 0f, peak = 0f;

        // One frame set at a time, at every position: whichever part's core it reaches must see it.
        for (int at = 0; at < frames; at++)
        {
            using Tensor latent = Impulse(config, frames, at);
            using Tensor whole = vae.Decode(cpu, latent);
            using Tensor atReach = vae.DecodeTiled(cpu, latent, core, reach);
            using Tensor below = vae.DecodeTiled(cpu, latent, core, reach - 1);
            peak = MathF.Max(peak, Peak(whole));
            differenceAtReach = MathF.Max(differenceAtReach, MaxDifference(whole, atReach));
            differenceBelow = MathF.Max(differenceBelow, MaxDifference(whole, below));
        }

        output.WriteLine($"{name}: reach {reach} frames, whole-decode peak {peak:E3}; largest tiled-against-whole difference "
            + $"{differenceAtReach:E3} at the reach, {differenceBelow:E3} one frame below it");
        Assert.True(differenceAtReach <= 1e-5f * peak, $"{name}: a halo of the reach {reach} differs from the whole decode by {differenceAtReach:E3}");
        Assert.True(differenceBelow > 1e-3f * differenceAtReach && differenceBelow > 0f,
            $"{name}: a halo one below the reach ({reach - 1}) gave the whole decode's samples, so the reach is larger than the dependency");
        TinyOobleck.DisposeAll(weights);
    }

    [Theory]
    [InlineData("Yue2", 12)]
    [InlineData("AceStep15", 9)]
    [InlineData("StableAudioOpen", 10)]
    [InlineData("TwoStages", 34)]
    public void TheReachOfEachStructure(string name, int expected)
    {
        int reach = Structure(name).DecodeReachFrames();
        output.WriteLine($"{name}: {reach}");
        Assert.Equal(expected, reach);
    }

    [Theory]
    [InlineData("Yue2")]
    [InlineData("AceStep15")]
    [InlineData("StableAudioOpen")]
    public void DecodeInPartsMatchesTheWholeDecodeOnARealisticLatent(string name)
    {
        OobleckConfig config = Structure(name);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        using Tensor latent = TinyOobleck.Latent(300, config.DecoderInputChannels);
        List<(int Done, int Total)> ticks = [];

        using Tensor whole = vae.Decode(cpu, latent);
        using Tensor parts = vae.DecodeInParts(cpu, latent, 64, CancellationToken.None, (done, total) => ticks.Add((done, total)));

        float difference = MaxDifference(whole, parts), peak = Peak(whole);
        output.WriteLine($"{name}: 300 frames in parts of 64, largest difference {difference:E3} against a peak of {peak:E3}");
        Assert.True(difference <= 1e-5f * peak, $"{difference:E3} against a peak of {peak:E3}");
        Assert.Equal([(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)], ticks);
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void DecodeInPartsUsesTheReachWhenItIsAboveTheDefaultHalo()
    {
        OobleckConfig config = Deep;
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        int reach = config.DecodeReachFrames();
        Assert.True(reach > OobleckVae.DefaultHaloFrames, $"the structure's reach is {reach}");
        using Tensor latent = TinyOobleck.Latent(260, config.DecoderInputChannels);

        using Tensor whole = vae.Decode(cpu, latent);
        using Tensor parts = vae.DecodeInParts(cpu, latent, 40, CancellationToken.None, onPart: null);
        using Tensor defaultHalo = vae.DecodeTiled(cpu, latent, 40, OobleckVae.DefaultHaloFrames);

        float peak = Peak(whole);
        output.WriteLine($"reach {reach}: parts differ by {MaxDifference(whole, parts):E3}, a halo of {OobleckVae.DefaultHaloFrames} by {MaxDifference(whole, defaultHalo):E3} "
            + $"(peak {peak:E3})");
        Assert.True(MaxDifference(whole, parts) <= 1e-5f * peak);
        Assert.True(MaxDifference(whole, defaultHalo) > 1e-3f * peak);
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void ASongOfOnePartIsTheWholeDecodeBitForBit()
    {
        OobleckConfig config = Structure("AceStep15");
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        using Tensor latent = TinyOobleck.Latent(90, config.DecoderInputChannels);
        List<(int Done, int Total)> ticks = [];

        using Tensor whole = vae.Decode(cpu, latent);
        using Tensor parts = vae.DecodeInParts(cpu, latent, 90, CancellationToken.None, (done, total) => ticks.Add((done, total)));

        Assert.True(whole.AsReadOnlySpan<float>().SequenceEqual(parts.AsReadOnlySpan<float>()));
        Assert.Equal([(1, 1)], ticks);
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void TheTokenIsCheckedBetweenPartsAndNoPartRunsAfterIt()
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using Tensor latent = TinyOobleck.Latent(600, 3);

        using ProbeBackend before = ProbeBackend.Create();
        before.LatentChannels = 3;
        using CancellationTokenSource early = new();
        early.Cancel();
        Assert.Throws<OperationCanceledException>(() => vae.DecodeInParts(before.Backend, latent, 200, early.Token, onPart: null));
        Assert.Equal(0, before.Decodes);

        using ProbeBackend during = ProbeBackend.Create();
        during.LatentChannels = 3;
        using CancellationTokenSource midway = new();
        int done = 0;
        Assert.Throws<OperationCanceledException>(() => vae.DecodeInParts(during.Backend, latent, 200, midway.Token, (finished, _) =>
        {
            done = finished;
            midway.Cancel();
        }));
        Assert.Equal(1, done);
        Assert.Equal(1, during.Decodes);
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void TheDefaultDecodeInPartsChecksTheTokenDecodesOnceAndReportsOnePart()
    {
        CountingDecoder decoder = new();
        List<(int Done, int Total)> ticks = [];
        using CancellationTokenSource stopped = new();
        stopped.Cancel();
        using CpuBackend cpu = new();
        using Tensor latent = TinyOobleck.Latent(8);

        Assert.Throws<OperationCanceledException>(() => ((IAudioLatentDecoder)decoder).DecodeInParts(cpu, latent, 4, stopped.Token, null));
        Assert.Equal(0, decoder.Decodes);

        using Tensor audio = ((IAudioLatentDecoder)decoder).DecodeInParts(cpu, latent, 4, CancellationToken.None, (done, total) => ticks.Add((done, total)));
        Assert.Equal(1, decoder.Decodes);
        Assert.Equal([(1, 1)], ticks);
    }

    /// <summary>The 1024-frame core halves to 512 and then 256, where a part fits: the device refuses any tensor above the size one 256-frame part needs.</summary>
    [Fact]
    public void ARefusedPartHalvesTheCoreAndTheSongStillComesOutRight()
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        Logs.SetLogger((level, message) => _lines.Enqueue((level, message)));
        using ProbeBackend probe = ProbeBackend.Create();
        probe.LatentChannels = 3;
        long limit = LargestOutputBytes(config, 256 + 2 * config.DecodeReachFrames());
        probe.Refuse = (_, tensor, _) => Tensor.ComputeByteSize(tensor.Shape, tensor.DType) > limit;
        using Tensor latent = TinyOobleck.Latent(3000, 3);
        List<(int Done, int Total)> ticks = [];

        using Tensor parts = vae.DecodeInParts(probe.Backend, latent, 1024, CancellationToken.None, (done, total) => ticks.Add((done, total)));

        using CpuBackend cpu = new();
        using Tensor whole = vae.Decode(cpu, latent);
        Assert.True(MaxDifference(whole, parts) <= 1e-5f * Peak(whole));
        Assert.Equal(2, probe.Trims);
        Assert.Equal(0, probe.ActivationFrees);
        AssertTheFractionNeverGoesBack(ticks);
        Assert.Equal((3000, 3000), ticks[^1]);
        Assert.Equal(2, Fallbacks());
        TinyOobleck.DisposeAll(weights);
    }

    /// <summary>The device refuses the third part's first big tensor once: the two finished parts are not decoded again, and the rest goes on at half the core.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFinishedPartIsNeverDecodedAgainAfterARefusal(bool wrapped)
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        Logs.SetLogger((level, message) => _lines.Enqueue((level, message)));
        using ProbeBackend probe = ProbeBackend.Create();
        probe.LatentChannels = 3;
        bool refused = false;
        probe.Fail = (name, _, _) =>
        {
            if (refused || probe.Decodes != 3 || name != "ConvTranspose1d") return null;
            refused = true;
            OutOfVramException full = new(1 << 30, 1 << 20);
            return wrapped ? new AggregateException(new InvalidOperationException("launch failed", full)) : full;
        };
        using Tensor latent = TinyOobleck.Latent(2400, 3);
        List<(int Done, int Total)> ticks = [];

        using Tensor parts = vae.DecodeInParts(probe.Backend, latent, 512, CancellationToken.None, (done, total) => ticks.Add((done, total)));

        using CpuBackend cpu = new();
        using Tensor whole = vae.Decode(cpu, latent);
        Assert.True(MaxDifference(whole, parts) <= 1e-5f * Peak(whole));
        Assert.True(refused);
        Assert.Equal(ticks.Count + 1, probe.Decodes);
        Assert.Equal(1, probe.Trims);
        Assert.Equal(0, probe.ActivationFrees);
        Assert.Equal(1, Fallbacks());
        Assert.Equal([(1, 5), (2, 5)], ticks.Take(2));
        Assert.Equal((2400, 2400), ticks[^1]);
        AssertTheFractionNeverGoesBack(ticks);
        TinyOobleck.DisposeAll(weights);
    }

    private static void AssertTheFractionNeverGoesBack(List<(int Done, int Total)> ticks)
    {
        double last = 0;
        foreach ((int done, int total) in ticks)
        {
            double fraction = done / (double)total;
            Assert.True(fraction >= last, $"progress went back from {last:0.000} to {fraction:0.000} at {done} of {total}");
            last = fraction;
        }
    }

    /// <summary>A device that refuses everything: the core goes down to 128 and then one error ends the decode, which says a repeat of the run cannot help.</summary>
    [Theory]
    [InlineData(3000, 3, 4)]
    [InlineData(300, 2, 3)]
    [InlineData(128, 0, 1)]
    [InlineData(100, 0, 1)]
    public void APartRefusedAtTheSmallestCoreEndsTheDecodeWithOneClearError(int frames, int trims, int attempts)
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        Logs.SetLogger((level, message) => _lines.Enqueue((level, message)));
        using ProbeBackend probe = ProbeBackend.Create();
        probe.LatentChannels = 3;
        probe.Refuse = (_, _, _) => true;
        using Tensor latent = TinyOobleck.Latent(frames, 3);

        OutOfVramException error = Assert.Throws<OutOfVramException>(
            () => vae.DecodeInParts(probe.Backend, latent, 1024, CancellationToken.None, onPart: null));

        Assert.True(error.RetryCannotHelp);
        Assert.Contains("decode stage", error.Message, StringComparison.Ordinal);
        Assert.Contains("128", error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("not started", error.Message, StringComparison.Ordinal);
        Assert.IsType<OutOfVramException>(error.InnerException);
        Assert.Equal(trims, probe.Trims);
        Assert.Equal(attempts, probe.Decodes);
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void AFailureThatIsNotARefusalIsNotMistakenForOne()
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using ProbeBackend probe = ProbeBackend.Create();
        probe.LatentChannels = 3;
        probe.Fail = (name, _, _) => name == "ConvTranspose1d" ? new InvalidOperationException("kernel launch failed") : null;
        using Tensor latent = TinyOobleck.Latent(3000, 3);

        Assert.Throws<InvalidOperationException>(() => vae.DecodeInParts(probe.Backend, latent, 1024, CancellationToken.None, onPart: null));

        Assert.Equal(0, probe.Trims);
        Assert.Equal(1, probe.Decodes);
        TinyOobleck.DisposeAll(weights);
    }

    /// <summary>Whatever op fails, every tensor the decoder had made by then is freed: a refused part leaves nothing for the next one to find.</summary>
    [Fact]
    public void AnOpThatFailsLeavesNoTensorBehind()
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using Tensor latent = TinyOobleck.Latent(40, 3);
        int ops;
        using (ProbeBackend dry = ProbeBackend.Create())
        {
            using Tensor audio = vae.Decode(dry.Backend, latent);
            ops = dry.Outputs.Count;
        }
        Assert.True(ops > 30);

        for (int failing = 0; failing < ops; failing++)
        {
            using ProbeBackend probe = ProbeBackend.Create();
            int at = failing;
            probe.Fail = (_, _, index) => index == at ? new OutOfVramException(1 << 20, 0) : null;

            Assert.Throws<OutOfVramException>(() => vae.Decode(probe.Backend, latent));

            for (int i = 0; i < probe.Outputs.Count; i++) Assert.False(IsAlive(probe.Outputs[i]), $"op {i} of a decode that failed at op {failing}");
        }
        TinyOobleck.DisposeAll(weights);
    }

    private int Fallbacks() => _lines.Count(line => line.Level == LogLevel.Warning && line.Message.Contains("[Oobleck]", StringComparison.Ordinal)
        && line.Message.Contains("refused", StringComparison.Ordinal));

    /// <summary>The bytes of the largest tensor one decode of <paramref name="frames"/> latent frames makes.</summary>
    private static long LargestOutputBytes(OobleckConfig config, long frames)
    {
        int[] widths = config.DecoderWidths(), strides = config.DecoderStrides();
        long time = frames, largest = (long)widths[0] * time;
        for (int i = 0; i < strides.Length; i++)
        {
            time = (time - 1) * strides[i] + 2L * strides[i] - 2L * ((strides[i] + 1) / 2);
            largest = Math.Max(largest, (long)widths[i + 1] * time);
        }
        return largest * sizeof(float);
    }

    private static unsafe bool IsAlive(Tensor tensor)
    {
        try
        {
            return tensor.DataPointer != null;
        }
        catch (ObjectDisposedException)
        {
            return false;
        }
    }

    private sealed class CountingDecoder : IAudioLatentDecoder
    {
        public int Decodes { get; private set; }

        public Tensor Decode(IBackend backend, Tensor latent)
        {
            Decodes++;
            return new Tensor(new TensorShape(1, 2, 4), DType.F32);
        }

        public IEnumerable<Tensor> EnumerateWeights() => [];
    }
}
