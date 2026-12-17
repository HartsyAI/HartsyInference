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

/// <summary>The encode in parts: the context each part needs for every real Oobleck structure, the stop between parts, the fall back to smaller parts when
/// the device refuses one, and the release of what a failed part held. Random weights in the real structures, so they run on a CPU in seconds.</summary>
public sealed class OobleckEncodeInPartsTests(ITestOutputHelper output) : IDisposable
{
    private readonly ConcurrentQueue<(LogLevel Level, string Message)> _lines = new();

    public void Dispose() => Logs.SetLogger((_, message) => Console.Error.WriteLine(message));

    private static OobleckConfig Structure(string name) => name switch
    {
        "Yue2" => OobleckConfig.Yue2 with { EncoderHiddenSize = 4, DecoderInputChannels = 2, DecoderChannels = 2 },
        "AceStep15" => OobleckConfig.AceStep15 with { EncoderHiddenSize = 4, DecoderInputChannels = 2, DecoderChannels = 2 },
        "StableAudioOpen" => OobleckConfig.StableAudioOpen with { EncoderHiddenSize = 4, DecoderInputChannels = 2, DecoderChannels = 2 },
        "TwoStages" => TinyOobleck.ConfigWith(2),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    private static OobleckVae Load(OobleckConfig config, out Dictionary<string, Tensor> weights)
    {
        weights = TinyOobleck.StrongWeights(config, withEncoder: true);
        OobleckVae vae = new(config);
        vae.LoadWeights(weights);
        return vae;
    }

    /// <summary>Host PCM <c>[1, channels, frames · hop]</c> of a slow and a fast sine, so no two stretches look alike.</summary>
    private static Tensor Pcm(OobleckConfig config, int frames, int seed = 0)
    {
        Tensor pcm = new(new TensorShape(1, config.AudioChannels, frames * config.HopLength), DType.F32);
        Span<float> values = pcm.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Sin((i + seed) * 0.013f) + 0.3f * MathF.Sin((i + seed) * 0.71f);
        return pcm;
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

    /// <summary>The latent frame <paramref name="frame"/> of <paramref name="latent"/> (every channel), as it was written.</summary>
    private static float[] Frame(Tensor latent, int frame)
    {
        int channels = (int)latent.Shape[1], frames = (int)latent.Shape[2];
        ReadOnlySpan<float> values = latent.AsReadOnlySpan<float>();
        float[] result = new float[channels];
        for (int c = 0; c < channels; c++) result[c] = values[c * frames + frame];
        return result;
    }

    [Theory]
    [InlineData("Yue2", 10)]
    [InlineData("AceStep15", 7)]
    [InlineData("StableAudioOpen", 8)]
    [InlineData("TwoStages", 32)]
    public void TheReachOfEachEncoderStructure(string name, int expected)
    {
        int reach = Structure(name).EncodeReachFrames();
        output.WriteLine($"{name}: {reach}");
        Assert.Equal(expected, reach);
    }

    /// <summary>A frame depends on the samples up to the reach and on none beyond it, which is also the proof that nothing in the encoder is global.</summary>
    [Theory]
    [InlineData("Yue2")]
    [InlineData("AceStep15")]
    [InlineData("StableAudioOpen")]
    [InlineData("TwoStages")]
    public void AFrameNeedsExactlyTheReachOfSamplesAndNoMore(string name)
    {
        OobleckConfig config = Structure(name);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        int reach = config.EncodeReachFrames(), hop = config.HopLength, frame = reach + 2, frames = frame + reach + 3;
        using Tensor pcm = Pcm(config, frames);
        using Tensor whole = vae.EncodeMode(cpu, pcm);
        float[] expected = Frame(whole, frame);

        // The last sample of the frame just outside the reach, and the last of the one just inside it, to the left; the first samples likewise to the right.
        bool OutsideLeft() => Differs((frame - reach) * hop - 1);
        bool InsideLeft() => Differs((frame - reach + 1) * hop - 1);
        bool OutsideRight() => Differs((frame + reach + 1) * hop);
        bool InsideRight() => Differs((frame + reach) * hop);
        bool Differs(int sample)
        {
            using Tensor changed = Pcm(config, frames);
            changed.AsSpan<float>()[sample] += 1f;
            using Tensor latent = vae.EncodeMode(cpu, changed);
            return !Frame(latent, frame).SequenceEqual(expected);
        }

        bool evenStrides = config.DownsamplingRatios.All(ratio => ratio % 2 == 0);
        bool outsideLeft = OutsideLeft(), insideLeft = InsideLeft(), outsideRight = OutsideRight(), insideRight = InsideRight();
        output.WriteLine($"{name}: reach {reach} frames of {hop} samples; a change just outside moves the frame: left {outsideLeft}, right {outsideRight}; "
            + $"just inside: left {insideLeft}, right {insideRight}");
        Assert.False(outsideLeft);
        Assert.False(outsideRight);
        // An odd stride reads further to one side than the other, so only the wider side is certain to show.
        if (evenStrides) Assert.True(insideLeft && insideRight);
        else Assert.True(insideLeft || insideRight);
        TinyOobleck.DisposeAll(weights);
    }

    [Theory]
    [InlineData("Yue2")]
    [InlineData("AceStep15")]
    [InlineData("StableAudioOpen")]
    [InlineData("TwoStages")]
    public void PartsGiveTheSamplesOfTheWholeEncode(string name)
    {
        OobleckConfig config = Structure(name);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        // Cores that do not divide the song, and a last part of one frame, which is shorter than the reach.
        int core = 40, frames = 4 * core + 1;
        using Tensor pcm = Pcm(config, frames);
        using Tensor whole = vae.EncodeMode(cpu, pcm);
        List<(int Done, int Total)> ticks = [];

        using Tensor parts = vae.EncodeInParts(cpu, pcm, core, CancellationToken.None, (done, total) => ticks.Add((done, total)));

        float difference = MaxDifference(whole, parts);
        output.WriteLine($"{name}: {frames} frames in parts of {core}, largest difference {difference:E3} against a peak of {Peak(whole):E3}");
        Assert.True(difference <= 1e-5f * Peak(whole));
        Assert.Equal([(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)], ticks);
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void ASourceOfOnePartIsTheWholeEncodeBitForBit()
    {
        OobleckConfig config = Structure("TwoStages");
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        using Tensor pcm = Pcm(config, 90);
        using Tensor whole = vae.EncodeMode(cpu, pcm);
        List<(int Done, int Total)> ticks = [];

        using Tensor parts = vae.EncodeInParts(cpu, pcm, 90, CancellationToken.None, (done, total) => ticks.Add((done, total)));

        Assert.Equal(0f, MaxDifference(whole, parts));
        Assert.Equal([(1, 1)], ticks);
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void ASourceThatIsNotAWholeNumberOfFramesIsRefusedByName()
    {
        OobleckConfig config = Structure("TwoStages");
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        using Tensor pcm = new(new TensorShape(1, config.AudioChannels, 4 * 30 + 1), DType.F32);

        Assert.Throws<ArgumentException>(() => vae.EncodeInParts(cpu, pcm, 8, CancellationToken.None, onPart: null));
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void TheDefaultEncodeInPartsChecksTheTokenEncodesOnceAndReportsOnePart()
    {
        CountingEncoder encoder = new();
        List<(int Done, int Total)> ticks = [];
        using CancellationTokenSource cancel = new();
        using Tensor pcm = new(new TensorShape(1, 2, 8), DType.F32);

        using Tensor latent = ((IAudioLatentEncoder)encoder).EncodeInParts(new CpuBackend(), pcm, 4, cancel.Token, (done, total) => ticks.Add((done, total)));
        cancel.Cancel();

        Assert.Equal(1, encoder.Encodes);
        Assert.Equal([(1, 1)], ticks);
        Assert.Throws<OperationCanceledException>(() => ((IAudioLatentEncoder)encoder).EncodeInParts(new CpuBackend(), pcm, 4, cancel.Token, null));
        Assert.Equal(1, encoder.Encodes);
    }

    [Fact]
    public void TheTokenIsCheckedBetweenPartsAndNoPartRunsAfterIt()
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using ProbeBackend probe = ProbeBackend.Create();
        probe.LatentChannels = config.AudioChannels;
        using Tensor pcm = Pcm(config, 3000);
        using CancellationTokenSource cancel = new();

        Assert.Throws<OperationCanceledException>(() => vae.EncodeInParts(probe.Backend, pcm, 1024, cancel.Token, (_, _) => cancel.Cancel()));

        Assert.Equal(1, probe.Decodes);
        using CancellationTokenSource before = new();
        before.Cancel();
        using ProbeBackend none = ProbeBackend.Create();
        none.LatentChannels = config.AudioChannels;
        Assert.Throws<OperationCanceledException>(() => vae.EncodeInParts(none.Backend, pcm, 1024, before.Token, null));
        Assert.Equal(0, none.Decodes);
        TinyOobleck.DisposeAll(weights);
    }

    /// <summary>The device refuses one part, whichever it is: the finished parts are not encoded again, the core halves, the samples are the whole encode's, the progress never
    /// goes back, and the activations are not freed (a source on the host needs no such thing, but the shared fallback must never do it).</summary>
    [Theory]
    [InlineData(300, 1)]
    [InlineData(3000, 1)]
    [InlineData(3000, 2)]
    [InlineData(3000, 3)]
    public void ARefusedPartHalvesTheCoreAndTheSourceStillComesOutRight(int frames, int refusedPart)
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        Logs.SetLogger((level, message) => _lines.Enqueue((level, message)));
        using ProbeBackend probe = ProbeBackend.Create();
        probe.LatentChannels = config.AudioChannels;
        bool refused = false;
        probe.Refuse = (name, _, _) =>
        {
            if (refused || name != "Snake" || probe.Decodes != refusedPart) return false;
            refused = true;
            return true;
        };
        using Tensor pcm = Pcm(config, frames);
        List<(int Done, int Total)> ticks = [];

        using Tensor parts = vae.EncodeInParts(probe.Backend, pcm, 1024, CancellationToken.None, (done, total) => ticks.Add((done, total)));

        using CpuBackend cpu = new();
        using Tensor whole = vae.EncodeMode(cpu, pcm);
        Assert.True(refused);
        Assert.True(MaxDifference(whole, parts) <= 1e-5f * Peak(whole));
        Assert.Equal(1, probe.Trims);
        Assert.Equal(0, probe.ActivationFrees);
        Assert.Equal(1, Fallbacks());
        Assert.Equal(ticks.Count + 1, probe.Decodes);
        Assert.Equal((frames, frames), ticks[^1]);
        double last = 0;
        foreach ((int done, int total) in ticks)
        {
            Assert.True(done / (double)total >= last, $"progress went back at {done} of {total}");
            last = done / (double)total;
        }
        TinyOobleck.DisposeAll(weights);
    }

    /// <summary>A device that refuses everything: the core goes down to 128 and then one error ends the encode, which says a repeat of the run cannot help.</summary>
    [Theory]
    [InlineData(3000, 3, 4)]
    [InlineData(300, 2, 3)]
    [InlineData(128, 0, 1)]
    [InlineData(100, 0, 1)]
    public void APartRefusedAtTheSmallestCoreEndsTheEncodeWithOneClearError(int frames, int trims, int attempts)
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        Logs.SetLogger((level, message) => _lines.Enqueue((level, message)));
        using ProbeBackend probe = ProbeBackend.Create();
        probe.LatentChannels = config.AudioChannels;
        probe.Refuse = (_, _, _) => true;
        using Tensor pcm = Pcm(config, frames);

        OutOfVramException error = Assert.Throws<OutOfVramException>(
            () => vae.EncodeInParts(probe.Backend, pcm, 1024, CancellationToken.None, onPart: null));

        Assert.True(error.RetryCannotHelp);
        Assert.Contains("encode stage", error.Message, StringComparison.Ordinal);
        Assert.Contains("128", error.Message, StringComparison.Ordinal);
        Assert.Equal(trims, probe.Trims);
        Assert.Equal(attempts, probe.Decodes);
        Assert.Equal(0, probe.ActivationFrees);
        TinyOobleck.DisposeAll(weights);
    }

    [Fact]
    public void AFailureThatIsNotARefusalIsNotMistakenForOne()
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using ProbeBackend probe = ProbeBackend.Create();
        probe.LatentChannels = config.AudioChannels;
        probe.Fail = (name, _, _) => name == "Snake" ? new InvalidOperationException("kernel launch failed") : null;
        using Tensor pcm = Pcm(config, 3000);

        Assert.Throws<InvalidOperationException>(() => vae.EncodeInParts(probe.Backend, pcm, 1024, CancellationToken.None, onPart: null));

        Assert.Equal(0, probe.Trims);
        Assert.Equal(1, probe.Decodes);
        TinyOobleck.DisposeAll(weights);
    }

    /// <summary>Whatever op fails, every tensor the encoder had made by then is freed: a refused part leaves nothing for the next one to find.</summary>
    [Fact]
    public void AnOpThatFailsLeavesNoTensorBehind()
    {
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: 3);
        using OobleckVae vae = Load(config, out Dictionary<string, Tensor> weights);
        using CpuBackend cpu = new();
        using Tensor pcm = Pcm(config, 40);
        int ops;
        using (ProbeBackend dry = ProbeBackend.Create())
        {
            using Tensor latent = vae.EncodeMode(dry.Backend, pcm);
            ops = dry.Outputs.Count;
        }
        Assert.True(ops > 30);

        for (int failing = 0; failing < ops; failing++)
        {
            using ProbeBackend probe = ProbeBackend.Create();
            int at = failing;
            probe.Fail = (_, _, index) => index == at ? new OutOfVramException(1 << 20, 0) : null;

            Assert.Throws<OutOfVramException>(() => vae.EncodeMode(probe.Backend, pcm));

            for (int i = 0; i < probe.Outputs.Count; i++) Assert.False(IsAlive(probe.Outputs[i]), $"op {i} of an encode that failed at op {failing}");
        }
        TinyOobleck.DisposeAll(weights);
    }

    private int Fallbacks() => _lines.Count(line => line.Level == LogLevel.Warning && line.Message.Contains("[Oobleck]", StringComparison.Ordinal)
        && line.Message.Contains("encode part", StringComparison.Ordinal));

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

    private sealed class CountingEncoder : IAudioLatentEncoder
    {
        public int Encodes { get; private set; }

        public bool CanEncode => true;

        public int AudioChannels => 2;

        public Tensor EncodeMode(IBackend backend, Tensor pcm)
        {
            Encodes++;
            return new Tensor(new TensorShape(1, 4, 2), DType.F32);
        }
    }

    /// <summary>The encode's raw copies go through <see cref="OobleckParts.CopyRows"/>. A copy that would start or end outside its row (the wrong offset a part
    /// slice would make at the last part) must throw before it writes, not read or write past the tensor.</summary>
    [Fact]
    public unsafe void ACopyThatReachesPastItsRowThrowsBeforeAnyByteIsWritten()
    {
        using Tensor source = new(new TensorShape(2, 8), DType.F32);
        using Tensor destination = new(new TensorShape(2, 8), DType.F32);
        source.AsSpan<float>().Fill(1f);
        destination.AsSpan<float>().Fill(7f);
        float* s = (float*)source.DataPointer, d = (float*)destination.DataPointer;

        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => OobleckParts.CopyRows(s, 8, 5, d, 8, 0, 2, 4, "test"));

        Assert.Contains("out of range", error.Message);
        Assert.All(destination.AsReadOnlySpan<float>().ToArray(), value => Assert.Equal(7f, value));
    }

    [Fact]
    public unsafe void ACopyInsideItsRowsMovesEveryRow()
    {
        using Tensor source = new(new TensorShape(2, 8), DType.F32);
        using Tensor destination = new(new TensorShape(2, 8), DType.F32);
        for (int i = 0; i < 16; i++) source.AsSpan<float>()[i] = i;
        destination.AsSpan<float>().Fill(-1f);
        float* s = (float*)source.DataPointer, d = (float*)destination.DataPointer;

        OobleckParts.CopyRows(s, 8, 2, d, 8, 4, 2, 3, "test");

        float[] moved = destination.AsReadOnlySpan<float>().ToArray();
        Assert.Equal(new float[] { -1, -1, -1, -1, 2, 3, 4, -1 }, moved[..8]);
        Assert.Equal(new float[] { -1, -1, -1, -1, 10, 11, 12, -1 }, moved[8..]);
    }
}
