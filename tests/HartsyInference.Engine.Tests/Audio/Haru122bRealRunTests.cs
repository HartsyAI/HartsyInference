using System.Diagnostics;
using System.Text;
using HartsyInference.Audio.Dsp.Filtering;
using HartsyInference.Audio.Models.Haru;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Engine.Audio;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>A conversation with the real Haru-122B on a CUDA device, for the GPU server. Opt-in: <c>HARU122B_DIR</c> holds the release files (searched
/// by name, so the repository's folder layout does not matter), <c>HARU122B_INPUT</c> a mono 16-bit PCM wav of the user at any rate;
/// <c>HARU122B_OUT</c> (default the current folder) receives <c>reply.wav</c>, <c>text.txt</c> and <c>run.json</c>. Reports load time, per-frame wall
/// time against the 133 ms frame, the expert cache's uploads, hits and bytes per frame, peak device memory and peak process memory. A pass is a run
/// to the end with finite, non-silent audio and a text stream; speed is reported, not asserted.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Haru122bRealRunTests(ITestOutputHelper output)
{
    private const string DefaultCard = "You are Haru, a friendly assistant. Answer briefly and kindly.";

    [Fact]
    public void RealRelease_RunsAConversation_AndReportsTimeCacheAndMemory()
    {
        string? dir = Environment.GetEnvironmentVariable("HARU122B_DIR"), input = Environment.GetEnvironmentVariable("HARU122B_INPUT");
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir) || string.IsNullOrEmpty(input) || !File.Exists(input))
        {
            Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", "HARU122B_DIR or HARU122B_INPUT is not set to an existing path.");
            return;
        }
        string outDir = Environment.GetEnvironmentVariable("HARU122B_OUT") ?? Directory.GetCurrentDirectory();
        Directory.CreateDirectory(outDir);
        int frames = int.TryParse(Environment.GetEnvironmentVariable("HARU122B_FRAMES"), out int n) ? n : 80;
        string card = Environment.GetEnvironmentVariable("HARU122B_CARD") ?? DefaultCard;
        Haru122bModel.Release release = Haru122bModel.Parse(Environment.GetEnvironmentVariable("HARU122B_RELEASE") ?? "160e");

        string Find(string name) => Directory.EnumerateFiles(dir, Path.GetFileName(name), SearchOption.AllDirectories).FirstOrDefault()
            ?? throw new FileNotFoundException($"{name} is not under {dir}");
        string config = Find("config.json"), tokenizer = Find("tokenizer.json"), codec = Find("codec.safetensors");
        string audio = Find(release.Audio.Name), firstShard = Find(release.FirstShard.Name);
        Find(release.SecondShard.Name);   // the reader finds it beside the first

        using IBackend backend = BackendFactory.CreateCuda(0);
        (long freeBefore, long total) = backend.GetVramInfo();
        Stopwatch clock = Stopwatch.StartNew();
        Haru122bModel.ExpertCacheScope? scope = null;
        using HaruPipeline pipeline = HaruPipeline.LoadGguf(backend, config, tokenizer, firstShard, [audio, codec],
            attachExpertOffload: target => scope = Haru122bModel.AttachExperts(backend, release, target));
        double loadSeconds = clock.Elapsed.TotalSeconds;
        Assert.NotNull(scope);
        long minFree = backend.GetVramInfo().FreeBytes;
        output.WriteLine($"load {loadSeconds:F1} s; device {(total - minFree) / 1048576.0:F0} MiB used of {total / 1048576.0:F0} after load ({(total - freeBefore) / 1048576.0:F0} before)");

        float[] user = ReadWav24k(input);
        using HaruDuplexSession session = pipeline.OpenSession(new HaruDuplexOptions { Temperature = 0f, Seed = 1 });
        int frameSamples = pipeline.FrameSamples;
        float[] prepared = HaruPipeline.PrepareReference(ReadOnlySpan<float>.Empty);
        float[] reply = new float[frames * frameSamples];
        StringBuilder text = new();
        List<double> seconds = [];
        List<(long Hits, long Misses, long Bytes)> cache = [];
        long hits0 = 0, misses0 = 0, bytes0 = 0;
        for (int i = 0; i < frames; i++)
        {
            Stopwatch frameClock = Stopwatch.StartNew();
            HaruFrame frame = i == 0
                ? session.Start(card, prepared)
                : session.Step(Slice(user, (i - 1) * frameSamples, frameSamples));
            seconds.Add(frameClock.Elapsed.TotalSeconds);
            frame.Audio.CopyTo(reply, i * frameSamples);
            text.Append(frame.Text);
            ExpertCacheStats stats = scope!.Offload.CacheBase.Stats;
            cache.Add((stats.Hits - hits0, stats.Misses - misses0, stats.BytesUploaded - bytes0));
            (hits0, misses0, bytes0) = (stats.Hits, stats.Misses, stats.BytesUploaded);
            minFree = Math.Min(minFree, backend.GetVramInfo().FreeBytes);
            if (frame.Done)
            {
                break;
            }
        }
        double[] sorted = [.. seconds];
        Array.Sort(sorted);
        double median = sorted[sorted.Length / 2], p99 = sorted[(int)((sorted.Length - 1) * 0.99)], max = sorted[^1], budget = 1.0 / 7.5;
        int over = sorted.Count(s => s > budget);
        long totalHits = cache.Sum(static c => c.Hits), totalMisses = cache.Sum(static c => c.Misses), totalBytes = cache.Sum(static c => c.Bytes);
        double hitRate = totalHits + totalMisses == 0 ? 0 : (double)totalHits / (totalHits + totalMisses);
        long peakRam = Process.GetCurrentProcess().PeakWorkingSet64;
        output.WriteLine($"{seconds.Count} frames: median {median * 1000:F0} ms, p99 {p99 * 1000:F0} ms, max {max * 1000:F0} ms, {over} over the {budget * 1000:F0} ms frame");
        output.WriteLine($"first frame {seconds[0] * 1000:F0} ms; stages: {session.Stages.Describe(budget)}");
        output.WriteLine($"expert cache: {totalMisses} uploads, {totalHits} hits (hit rate {hitRate:P1}), {totalBytes / 1048576.0:F0} MiB uploaded, "
            + $"{(seconds.Count > 1 ? totalBytes / 1048576.0 / (seconds.Count - 1) : 0):F1} MiB per frame");
        output.WriteLine($"peak device {(total - minFree) / 1048576.0:F0} MiB of {total / 1048576.0:F0}; peak process working set {peakRam / 1048576.0:F0} MiB (mapped file pages count)");
        output.WriteLine($"text: {text}");

        WriteWav(Path.Combine(outDir, "reply.wav"), reply.AsSpan(0, seconds.Count * frameSamples), 24000);
        File.WriteAllText(Path.Combine(outDir, "text.txt"), text.ToString());
        File.WriteAllText(Path.Combine(outDir, "run.json"), System.Text.Json.JsonSerializer.Serialize(new
        {
            release = release.Name, loadSeconds, frames = seconds.Count, medianMs = median * 1000, p99Ms = p99 * 1000, maxMs = max * 1000, framesOverBudget = over,
            firstFrameMs = seconds[0] * 1000, uploads = totalMisses, hits = totalHits, hitRate, uploadedMiB = totalBytes / 1048576.0,
            peakDeviceMiB = (total - minFree) / 1048576.0, totalDeviceMiB = total / 1048576.0, peakWorkingSetMiB = peakRam / 1048576.0,
            perFrameMs = seconds.Select(static s => s * 1000), perFrameUploads = cache.Select(static c => c.Misses), perFrameHits = cache.Select(static c => c.Hits),
        }));

        Assert.All(reply, static v => Assert.True(float.IsFinite(v), "the reply holds a NaN or infinity"));
        Assert.True(reply.Max(MathF.Abs) > 1e-4f, "the reply is silent");
        Assert.True(totalMisses + totalHits > 0, "the expert cache was never asked for an expert");
        Assert.False(string.IsNullOrWhiteSpace(text.ToString()), "the text stream is empty");
    }

    private static float[] Slice(float[] user, int start, int length)
    {
        float[] frame = new float[length];
        if (start < user.Length)
        {
            Array.Copy(user, start, frame, 0, Math.Min(length, user.Length - start));
        }
        return frame;
    }

    /// <summary>A mono 16-bit PCM wav at any rate, as 24 kHz floats.</summary>
    private static float[] ReadWav24k(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        int rate = BitConverter.ToInt32(bytes, 24), position = 12, dataStart = -1, dataLength = 0;
        while (position + 8 <= bytes.Length)
        {
            string id = Encoding.ASCII.GetString(bytes, position, 4);
            int size = BitConverter.ToInt32(bytes, position + 4);
            if (id == "data")
            {
                dataStart = position + 8;
                dataLength = Math.Min(size, bytes.Length - dataStart);
                break;
            }
            position += 8 + size + (size & 1);
        }
        Assert.True(dataStart > 0 && BitConverter.ToInt16(bytes, 22) == 1 && BitConverter.ToInt16(bytes, 34) == 16, "HARU122B_INPUT must be a mono 16-bit PCM wav");
        double[] pcm = new double[dataLength / 2];
        for (int i = 0; i < pcm.Length; i++)
        {
            pcm[i] = BitConverter.ToInt16(bytes, dataStart + 2 * i) / 32768.0;
        }
        double[] wide = rate == 24000 ? pcm : FourierResampler.Resample(pcm, rate, 24000);
        return [.. wide.Select(static v => (float)v)];
    }

    private static void WriteWav(string path, ReadOnlySpan<float> pcm, int rate)
    {
        using FileStream file = File.Create(path);
        using BinaryWriter w = new(file);
        w.Write("RIFF"u8);
        w.Write(36 + pcm.Length * 2);
        w.Write("WAVEfmt "u8);
        w.Write(16);
        w.Write((short)1);
        w.Write((short)1);
        w.Write(rate);
        w.Write(rate * 2);
        w.Write((short)2);
        w.Write((short)16);
        w.Write("data"u8);
        w.Write(pcm.Length * 2);
        foreach (float v in pcm)
        {
            w.Write((short)Math.Clamp(MathF.Round(v * 32767f), -32768f, 32767f));
        }
    }
}
