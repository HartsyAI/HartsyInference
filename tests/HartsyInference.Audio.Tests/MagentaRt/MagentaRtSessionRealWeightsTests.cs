using System.Diagnostics;
using HartsyInference.Audio.Io;
using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>A few frames of the real text-to-music stream on the CPU, with the F32 checkpoint and the real codec, timed per
/// frame. <c>MAGENTA_RT3_DIR</c> names the google/magenta-realtime-3 folder; the run holds about 10 GB of converted weights.</summary>
[Trait("Category", "Integration")]
public sealed class MagentaRtSessionRealWeightsTests(ITestOutputHelper log)
{
    private const int Frames = 4;

    // "disco funk" through the mapper at seed 0, from upstream's tests/test_musiccoca.py.
    private static readonly int[] DiscoFunk = [660, 1016, 208, 530, 589, 702, 376, 54, 203, 444, 36, 246];

    [RealWeightsFact("MAGENTA_RT3_DIR")]
    public void RealSession_StreamsValidFramesAndReportsTheTimePerFrame()
    {
        string root = RealWeightsFactAttribute.Resource("MAGENTA_RT3_DIR");
        CpuBackend backend = new();
        Stopwatch load = Stopwatch.StartNew();
        using MagentaDepthformer model = MagentaDepthformer.Open(Path.Combine(root, "checkpoints", "mrt3_base.safetensors"));
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamConfig.MagentaRt3,
            Path.Combine(root, "resources", "spectrostream", "decoder.safetensors"));
        log.WriteLine($"load {load.Elapsed.TotalSeconds:F1} s");
        using MagentaRtSession session = new(backend, model, decoder, new MagentaRtSessionOptions { Seed = 0, Style = DiscoFunk });

        int perFrame = session.FrameSamples * session.Channels;
        float[] audio = new float[Frames * perFrame];
        int[] codes = new int[Frames * session.Codebooks];
        double[] seconds = new double[Frames];
        for (int f = 0; f < Frames; f++)
        {
            Stopwatch clock = Stopwatch.StartNew();
            session.Generate(1, audio.AsSpan(f * perFrame, perFrame), codes.AsSpan(f * session.Codebooks, session.Codebooks));
            seconds[f] = clock.Elapsed.TotalSeconds;
            log.WriteLine($"frame {f}: {seconds[f]:F2} s, codes [{string.Join(',', codes[(f * 12)..((f + 1) * 12)])}]");
        }
        log.WriteLine($"steady frames: {seconds.Skip(1).Average():F2} s per 40 ms frame (CPU real-time factor "
            + $"{seconds.Skip(1).Average() / 0.04:F0})");

        Assert.Equal(48000, session.SampleRate);
        Assert.Equal(2, session.Channels);
        Assert.Equal(1920, session.FrameSamples);
        Assert.All(codes, c => Assert.InRange(c, 0, 1023));
        Assert.All(audio, s => Assert.True(float.IsFinite(s) && MathF.Abs(s) <= 1f));
    }

    /// <summary>The real stream on CUDA: time per frame and device memory, with the style switched halfway, as the live
    /// session runs it. <c>MAGENTA_RT3_FRAMES</c> sets the length (default 50) and <c>MAGENTA_RT3_WAV</c>, when set, keeps
    /// the audio. Logged, not asserted beyond valid output: the numbers go in the docs.</summary>
    [CudaRealWeightsFact("MAGENTA_RT3_DIR")]
    public void Cuda_RealSession_RealTimeFactorAndMemory()
    {
        string root = RealWeightsFactAttribute.Resource("MAGENTA_RT3_DIR");
        int frames = int.TryParse(Environment.GetEnvironmentVariable("MAGENTA_RT3_FRAMES"), out int n) && n > 4 ? n : 50;
        using IBackend backend = GpuDevices.OpenCuda();
        (long freeBefore, long total) = backend.GetVramInfo();
        Stopwatch load = Stopwatch.StartNew();
        using MagentaDepthformer model = MagentaDepthformer.Open(Path.Combine(root, "checkpoints", "mrt3_base.safetensors"));
        using SpectroStreamDecoder decoder = SpectroStreamDecoder.Load(SpectroStreamConfig.MagentaRt3,
            Path.Combine(root, "resources", "spectrostream", "decoder.safetensors"));
        backend.PreloadWeights([.. model.EnumerateWeights(), .. decoder.EnumerateWeights()]);
        long freeLoaded = backend.GetVramInfo().FreeBytes;
        log.WriteLine($"load {load.Elapsed.TotalSeconds:F1} s; device {(freeBefore - freeLoaded) / 1e9:F2} GB for weights of "
            + $"{total / 1e9:F1} GB");
        using MagentaRtSession session = new(backend, model, decoder, new MagentaRtSessionOptions { Seed = 0, Style = DiscoFunk });

        int perFrame = session.FrameSamples * session.Channels;
        float[] audio = new float[frames * perFrame];
        long freeMin = freeLoaded;
        Stopwatch clock = Stopwatch.StartNew();
        double warm = 0;
        for (int f = 0; f < frames; f++)
        {
            if (f == frames / 2) session.SetStyle(JazzPianoTrio);
            if (f == 3) warm = clock.Elapsed.TotalSeconds;
            session.Generate(1, audio.AsSpan(f * perFrame, perFrame));
            if (f % 10 == 0) freeMin = Math.Min(freeMin, backend.GetVramInfo().FreeBytes);
        }
        double perFrameSeconds = (clock.Elapsed.TotalSeconds - warm) / (frames - 3);
        log.WriteLine($"cuda session {perFrameSeconds * 1000:F1} ms per 40 ms frame, real-time factor {perFrameSeconds / 0.04:F3}; "
            + $"device in use at the peak {(total - freeMin) / 1e9:F2} GB ({(freeBefore - freeMin) / 1e9:F2} GB by this run)");
        if (Environment.GetEnvironmentVariable("MAGENTA_RT3_WAV") is { Length: > 0 } wav)
        {
            float[][] channels = [new float[frames * session.FrameSamples], new float[frames * session.FrameSamples]];
            for (int i = 0; i < channels[0].Length; i++)
            {
                channels[0][i] = audio[2 * i];
                channels[1][i] = audio[(2 * i) + 1];
            }
            using FileStream stream = File.Create(wav);
            WavFile.Write(stream, channels, session.SampleRate, WavSampleFormat.Pcm16);
        }
        Assert.All(audio, s => Assert.True(float.IsFinite(s) && MathF.Abs(s) <= 1f));
    }

    // "a jazz piano trio" through the mapper at seed 0, from upstream's tests/test_musiccoca.py.
    private static readonly int[] JazzPianoTrio = [555, 333, 237, 468, 451, 244, 82, 624, 719, 466, 168, 601];
}
