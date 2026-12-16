using System.Diagnostics;
using System.Text;
using HartsyInference.Audio.Dsp.Filtering;
using HartsyInference.Audio.Models.Haru;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Moe;
using HartsyInference.Engine.Audio;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>A conversation with the real Haru-122B on a CUDA device, for the GPU server. Opt-in: <c>HARU122B_DIR</c> holds the release files (searched
/// by name, so the repository's folder layout does not matter), <c>HARU122B_INPUT</c> a mono 16-bit PCM wav of the user at any rate;
/// <c>HARU122B_OUT</c> (default the current folder) receives <c>reply.wav</c>, <c>text.txt</c> and <c>run.json</c>. Reports load time, per-frame wall
/// time against the 133 ms frame, the expert cache's hits, admissions and per-call uploads (count, MiB and the host time waited) per frame, peak device
/// memory and peak process memory. Before the conversation it runs the trunk alone on a plain chat turn in Japanese and in English
/// (<c>HARU122B_TEXT_ONLY=0</c> turns that off) and writes <c>textonly.txt</c>. A pass is a run to the end with finite audio that holds speech, which is
/// at least one second of separate 100 ms windows whose RMS is above -45 dBFS, and a text stream; speed is reported, not asserted. <c>HARU122B_FRAMES</c> defaults to 160.</summary>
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
        int frames = int.TryParse(Environment.GetEnvironmentVariable("HARU122B_FRAMES"), out int n) ? n : 160;
        string card = ReadCard();
        Haru122bModel.Release release = Haru122bModel.Parse(Environment.GetEnvironmentVariable("HARU122B_RELEASE") ?? "160e");

        string Find(string name) => Directory.EnumerateFiles(dir, Path.GetFileName(name), SearchOption.AllDirectories).FirstOrDefault()
            ?? throw new FileNotFoundException($"{name} is not under {dir}");
        string config = Find("config.json"), codec = Find("codec.safetensors");
        string audio = Find(release.Audio.Name), firstShard = Find(release.FirstShard.Name);
        Find(release.SecondShard.Name);   // the reader finds it beside the first

        // HARU122B_HOST_COPY_MB: 0 turns the page-locked host copies of the experts off, a number caps them in MB, unset sizes them from the free RAM.
        if (long.TryParse(Environment.GetEnvironmentVariable("HARU122B_HOST_COPY_MB"), out long copyMb))
        {
            KnobStore.Set(EngineKnobs.MoeExpertHostCopyMb, copyMb);
        }
        using IBackend backend = BackendFactory.CreateCuda(0);
        (long freeBefore, long total) = backend.GetVramInfo();
        UploadTimings.Snapshot timings0 = UploadTimings.Read();
        Stopwatch clock = Stopwatch.StartNew();
        Haru122bModel.ExpertCacheScope? scope = null;
        using HaruPipeline pipeline = HaruPipeline.LoadGguf(backend, config, null, firstShard, [audio, codec],
            attachExpertOffload: target => scope = Haru122bModel.AttachExperts(backend, release, target));
        double loadSeconds = clock.Elapsed.TotalSeconds;
        UploadTimings.Snapshot loadTimings = UploadTimings.Read().Since(timings0);
        Assert.NotNull(scope);
        long minFree = backend.GetVramInfo().FreeBytes;
        output.WriteLine($"load {loadSeconds:F1} s; device {(total - minFree) / 1048576.0:F0} MiB used of {total / 1048576.0:F0} after load ({(total - freeBefore) / 1048576.0:F0} before)");
        output.WriteLine($"load host time: {Parts(loadTimings)}");

        Converse(pipeline, backend, scope, input, outDir, frames, card, release.Name, loadSeconds, total, minFree,
            Environment.GetEnvironmentVariable("HARU_REFERENCE"), loadTimings);
    }

    /// <summary>A control run of the released Haru-4B (the same conversation code as the 122B, no expert cache) so the two can be compared frame by frame.
    /// Opt-in: <c>HARU4B_DIR</c> holds <c>config.json</c>, <c>tokenizer.json</c> and <c>model.safetensors</c>, <c>HARU122B_INPUT</c> the user's wav,
    /// <c>HARU4B_BACKEND</c> is <c>cpu</c> or <c>cuda</c> (default cpu), <c>HARU4B_PRECISION</c> the precision (default native) and <c>HARU_REFERENCE</c>
    /// an optional voice reference wav. Same outputs as the 122B run.</summary>
    [Fact]
    public void Control_Haru4b_RunsTheSameConversation()
    {
        string? dir = Environment.GetEnvironmentVariable("HARU4B_DIR"), input = Environment.GetEnvironmentVariable("HARU122B_INPUT");
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir) || string.IsNullOrEmpty(input) || !File.Exists(input))
        {
            Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", "HARU4B_DIR or HARU122B_INPUT is not set to an existing path.");
            return;
        }
        string outDir = Environment.GetEnvironmentVariable("HARU122B_OUT") ?? Directory.GetCurrentDirectory();
        Directory.CreateDirectory(outDir);
        int frames = int.TryParse(Environment.GetEnvironmentVariable("HARU122B_FRAMES"), out int n) ? n : 160;
        string card = ReadCard();
        HaruPrecision precision = HaruWeights.TryParsePrecision(Environment.GetEnvironmentVariable("HARU4B_PRECISION") ?? "", out HaruPrecision parsed)
            ? parsed : HaruPrecision.Native;
        bool cuda = string.Equals(Environment.GetEnvironmentVariable("HARU4B_BACKEND"), "cuda", StringComparison.OrdinalIgnoreCase);
        using IBackend backend = cuda ? BackendFactory.CreateCuda(0) : new CpuBackend();
        (long freeBefore, long total) = cuda ? backend.GetVramInfo() : (0L, 0L);
        Stopwatch clock = Stopwatch.StartNew();
        string cache = Path.Combine(outDir, $"haru4b-{precision}.gguf");
        using HaruPipeline pipeline = HaruPipeline.Load(backend, Path.Combine(dir, "config.json"), Path.Combine(dir, "tokenizer.json"),
            Path.Combine(dir, "model.safetensors"), precision, cache);
        double loadSeconds = clock.Elapsed.TotalSeconds;
        long minFree = cuda ? backend.GetVramInfo().FreeBytes : 0;
        output.WriteLine($"load {loadSeconds:F1} s");
        Converse(pipeline, backend, null, input, outDir, frames, card, "haru-4b-" + precision, loadSeconds, total, minFree,
            Environment.GetEnvironmentVariable("HARU_REFERENCE"));
    }

    private void Converse(HaruPipeline pipeline, IBackend backend, Haru122bModel.ExpertCacheScope? scope, string input, string outDir, int frames, string card,
        string releaseName, double loadSeconds, long total, long minFree, string? referencePath, UploadTimings.Snapshot loadTimings = default)
    {
        if (Environment.GetEnvironmentVariable("HARU122B_TEXT_ONLY") != "0")
        {
            string plainPath = Path.Combine(outDir, "textonly.txt");
            Directory.CreateDirectory(outDir);
            File.WriteAllText(plainPath, string.Empty);
            foreach ((string name, string question) in new[] { ("ja", "朝ごはんにおすすめのものを教えてください。"), ("en", "What would you suggest for breakfast?") })
            {
                Stopwatch plainClock = Stopwatch.StartNew();
                (int[] ids, string answer) = pipeline.GenerateText($"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n", 32);
                string line = $"{name}: {plainClock.Elapsed.TotalSeconds:F1} s, {ids.Length} tokens [{string.Join(",", ids)}] {answer}";
                output.WriteLine("text only " + line);
                File.AppendAllText(plainPath, line + Environment.NewLine);
            }
        }

        float[] user = ReadWav24k(input);
        using HaruDuplexSession session = pipeline.OpenSession(new HaruDuplexOptions { Temperature = SamplerTemperature(), Seed = SamplerSeed(), TopLogits = 5 });
        int frameSamples = pipeline.FrameSamples;
        float[] prepared = HaruPipeline.PrepareReference(referencePath is { Length: > 0 } ? ReadWav24k(referencePath) : ReadOnlySpan<float>.Empty);
        float[] reply = new float[frames * frameSamples];
        StringBuilder text = new();
        List<double> seconds = [];
        List<(long Hits, long Admitted, long Bytes, long Streamed, long StreamedBytes, double WaitMs)> cache = [];
        List<string> trace = [];
        List<UploadTimings.Snapshot> parts = [];
        UploadTimings.Snapshot parts0 = UploadTimings.Read();
        long hits0 = 0, admitted0 = 0, bytes0 = 0, streamed0 = 0, streamedBytes0 = 0, wait0 = 0;
        for (int i = 0; i < frames; i++)
        {
            Stopwatch frameClock = Stopwatch.StartNew();
            HaruFrame frame = i == 0
                ? session.Start(card, prepared)
                : session.Step(Slice(user, (i - 1) * frameSamples, frameSamples));
            seconds.Add(frameClock.Elapsed.TotalSeconds);
            UploadTimings.Snapshot partsNow = UploadTimings.Read();
            parts.Add(partsNow.Since(parts0));
            parts0 = partsNow;
            frame.Audio.CopyTo(reply, i * frameSamples);
            text.Append(frame.Text);
            ExpertCacheStats stats = scope?.Offload.CacheBase.Stats ?? default;
            MoeOffloadStats where = scope?.Offload.Stats ?? default;
            cache.Add((stats.Hits - hits0, where.Admitted - admitted0, stats.BytesUploaded - bytes0, where.StreamedExperts - streamed0,
                where.StreamedBytes - streamedBytes0, (where.StreamedWaitTicks - wait0) * 1000.0 / Stopwatch.Frequency));
            (hits0, admitted0, bytes0, streamed0, streamedBytes0, wait0) = (stats.Hits, where.Admitted, stats.BytesUploaded, where.StreamedExperts,
                where.StreamedBytes, where.StreamedWaitTicks);
            trace.Add($"{i}: token {frame.Token} pad {frame.PadLogit:F2} eop {frame.EopLogit:F2} input RMS {FrameRms(user, (i - 1) * frameSamples, frameSamples):F4}, embedding RMS token {frame.TokenEmbeddingRms:F3} model stream {frame.ModelStreamRms:F3} user stream {frame.UserStreamRms:F3}, top [{string.Join(" ", frame.TopLogits.Select(static t => $"{t.Token}:{t.Logit:F2}"))}]");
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
        long totalHits = cache.Sum(static c => c.Hits), totalAdmitted = cache.Sum(static c => c.Admitted), totalBytes = cache.Sum(static c => c.Bytes);
        long totalStreamed = cache.Sum(static c => c.Streamed), totalStreamedBytes = cache.Sum(static c => c.StreamedBytes);
        double totalWaitMs = cache.Sum(static c => c.WaitMs);
        double hitRate = totalHits + totalStreamed == 0 ? 0 : (double)totalHits / (totalHits + totalStreamed);
        long peakRam = Process.GetCurrentProcess().PeakWorkingSet64;
        output.WriteLine($"{seconds.Count} frames: median {median * 1000:F0} ms, p99 {p99 * 1000:F0} ms, max {max * 1000:F0} ms, {over} over the {budget * 1000:F0} ms frame");
        output.WriteLine($"first frame {seconds[0] * 1000:F0} ms; stages: {session.Stages.Describe(budget)}");
        output.WriteLine($"first frame host time: {Parts(parts[0])}; not accounted for {(seconds[0] * 1000 - ExplainedMs(parts[0])):F0} ms of {seconds[0] * 1000:F0} ms");
        UploadTimings.Snapshot all = parts.Skip(1).Aggregate(default(UploadTimings.Snapshot), static (a, b) => new(a.ReadTicks + b.ReadTicks, a.ReadBytes + b.ReadBytes,
            a.HostCopyTicks + b.HostCopyTicks, a.HostCopyBytes + b.HostCopyBytes, a.HostCopies + b.HostCopies, a.StagedTicks + b.StagedTicks, a.StagedCalls + b.StagedCalls,
            a.PinnedSubmitTicks + b.PinnedSubmitTicks, a.PinnedUploads + b.PinnedUploads, a.PinnedBytes + b.PinnedBytes));
        double restMs = seconds.Skip(1).Sum() * 1000;
        output.WriteLine($"frames 1..{seconds.Count - 1} host time: {Parts(all)}; their wall time {restMs:F0} ms, not accounted for {restMs - ExplainedMs(all):F0} ms "
            + $"(the device's own copy and compute time, the dense layers and the host's other work)");
        output.WriteLine($"expert cache: {totalHits} hits, {totalStreamed} misses served from a per-call upload (hit rate {hitRate:P1}; {totalStreamedBytes / 1048576.0:F0} MiB, "
            + $"{totalWaitMs:F0} ms of host time waiting), {totalAdmitted} experts admitted ({totalBytes / 1048576.0:F0} MiB uploaded into the cache)");
        (double sound, double rms, double peak, double firstSound, string spans) = Speech(reply.AsSpan(0, seconds.Count * frameSamples), 24000);
        output.WriteLine($"reply: {sound:F1} s of speech (separate 100 ms windows above -45 dBFS), first at {(firstSound < 0 ? "none" : firstSound.ToString("F1") + " s")}, "
            + $"spans [{spans}] s, RMS {20 * Math.Log10(Math.Max(rms, 1e-9)):F1} dBFS, peak {20 * Math.Log10(Math.Max(peak, 1e-9)):F1} dBFS");
        output.WriteLine("frames: " + Environment.NewLine + string.Join(Environment.NewLine, trace.Take(24)));
        output.WriteLine($"peak device {(total - minFree) / 1048576.0:F0} MiB of {total / 1048576.0:F0}; peak process working set {peakRam / 1048576.0:F0} MiB (mapped file pages count)");
        output.WriteLine($"text: {text}");

        WriteWav(Path.Combine(outDir, "reply.wav"), reply.AsSpan(0, seconds.Count * frameSamples), 24000);
        File.WriteAllText(Path.Combine(outDir, "text.txt"), text.ToString());
        File.WriteAllText(Path.Combine(outDir, "run.json"), System.Text.Json.JsonSerializer.Serialize(new
        {
            release = releaseName, loadSeconds, frames = seconds.Count, medianMs = median * 1000, p99Ms = p99 * 1000, maxMs = max * 1000, framesOverBudget = over,
            firstFrameMs = seconds[0] * 1000, hits = totalHits, streamedMisses = totalStreamed, streamedMiB = totalStreamedBytes / 1048576.0,
            streamedWaitMs = totalWaitMs, admitted = totalAdmitted, hitRate, admittedMiB = totalBytes / 1048576.0,
            secondsAboveMinus45 = sound, replyRmsDbfs = 20 * Math.Log10(Math.Max(rms, 1e-9)), replyPeakDbfs = 20 * Math.Log10(Math.Max(peak, 1e-9)),
            firstSoundSeconds = firstSound, speechSpans = spans, frameTrace = trace,
            peakDeviceMiB = (total - minFree) / 1048576.0, totalDeviceMiB = total / 1048576.0, peakWorkingSetMiB = peakRam / 1048576.0,
            perFrameMs = seconds.Select(static s => s * 1000), perFrameStreamedMisses = cache.Select(static c => c.Streamed), perFrameStreamedMiB = cache.Select(static c => c.StreamedBytes / 1048576.0),
            hostCopyMb = Environment.GetEnvironmentVariable("HARU122B_HOST_COPY_MB"), loadHostTimeMs = Describe(loadTimings),
            perFrameHostTime = parts.Select(static p => Describe(p)), perFrameWaitMs = cache.Select(static c => c.WaitMs), perFrameAdmitted = cache.Select(static c => c.Admitted), perFrameHits = cache.Select(static c => c.Hits),
        }));

        Assert.All(reply, static v => Assert.True(float.IsFinite(v), "the reply holds a NaN or infinity"));
        Assert.True(scope is null || totalStreamed + totalHits > 0, "the expert cache was never asked for an expert");
        Assert.True(sound >= 1.0, $"the reply holds no speech: {sound:F1} s above -45 dBFS in 100 ms windows (peak {20 * Math.Log10(Math.Max(peak, 1e-9)):F1} dBFS, RMS {20 * Math.Log10(Math.Max(rms, 1e-9)):F1} dBFS)");
        Assert.False(string.IsNullOrWhiteSpace(text.ToString()), "the text stream is empty");
    }

    /// <summary>Host milliseconds the counted parts of an upload took: the file reads, the host copies made, the staged uploads (copy and wait) and the pinned
    /// submits. A read inside a host copy is counted in both, so the total subtracts it once.</summary>
    private static double ExplainedMs(UploadTimings.Snapshot p) =>
        UploadTimings.Snapshot.Ms(p.ReadTicks + p.StagedTicks + p.PinnedSubmitTicks + Math.Max(0, p.HostCopyTicks - p.ReadTicks));

    private static string Parts(UploadTimings.Snapshot p) =>
        $"file reads {UploadTimings.Snapshot.Ms(p.ReadTicks):F0} ms ({p.ReadBytes / 1048576.0:F0} MiB), host copies made {UploadTimings.Snapshot.Ms(p.HostCopyTicks):F0} ms "
        + $"({p.HostCopies} copies, {p.HostCopyBytes / 1048576.0:F0} MiB; includes their reads), staged uploads {UploadTimings.Snapshot.Ms(p.StagedTicks):F0} ms ({p.StagedCalls} weights), "
        + $"pinned submits {UploadTimings.Snapshot.Ms(p.PinnedSubmitTicks):F0} ms ({p.PinnedUploads} uploads, {p.PinnedBytes / 1048576.0:F0} MiB)";

    private static object Describe(UploadTimings.Snapshot p) => new
    {
        readMs = UploadTimings.Snapshot.Ms(p.ReadTicks), readMiB = p.ReadBytes / 1048576.0, hostCopyMs = UploadTimings.Snapshot.Ms(p.HostCopyTicks), hostCopies = p.HostCopies,
        hostCopyMiB = p.HostCopyBytes / 1048576.0, stagedMs = UploadTimings.Snapshot.Ms(p.StagedTicks), stagedWeights = p.StagedCalls,
        pinnedSubmitMs = UploadTimings.Snapshot.Ms(p.PinnedSubmitTicks), pinnedUploads = p.PinnedUploads, pinnedMiB = p.PinnedBytes / 1048576.0,
    };

    /// <summary>The speech in a reply, measured in separate 100 ms windows (no overlap, so a burst is counted once): the seconds whose window RMS is above -45 dBFS,
    /// the whole reply's RMS and peak, the time of the first such window in seconds (-1 for none), and the spans of consecutive loud windows as "from-to" seconds.</summary>
    private static (double Seconds, double Rms, double Peak, double FirstSeconds, string Spans) Speech(ReadOnlySpan<float> reply, int sampleRate)
    {
        int window = sampleRate / 10, windows = reply.Length / window;
        double limit = Math.Pow(10, -45 / 10.0), total = 0, peak = 0;
        foreach (float v in reply)
        {
            total += (double)v * v;
            peak = Math.Max(peak, Math.Abs(v));
        }
        int loudCount = 0, spanStart = -1;
        double first = -1;
        List<string> spans = [];
        for (int w = 0; w <= windows; w++)
        {
            bool loud = false;
            if (w < windows)
            {
                double sum = 0;
                foreach (float v in reply.Slice(w * window, window))
                {
                    sum += (double)v * v;
                }
                loud = sum / window > limit;
            }
            if (loud)
            {
                loudCount++;
                if (first < 0)
                {
                    first = w / 10.0;
                }
                if (spanStart < 0)
                {
                    spanStart = w;
                }
            }
            else if (spanStart >= 0)
            {
                spans.Add($"{spanStart / 10.0:F1}-{w / 10.0:F1}");
                spanStart = -1;
            }
        }
        return (loudCount / 10.0, Math.Sqrt(total / Math.Max(1, reply.Length)), peak, first, string.Join(" ", spans));
    }

    /// <summary>Sampling temperature: <c>HARU122B_TEMPERATURE</c>, else 0.7 as upstream. Greedy (0) is for parity and repeatability only: it leaves this base model nearly mute.</summary>
    private static float SamplerTemperature()
    {
        return float.TryParse(Environment.GetEnvironmentVariable("HARU122B_TEMPERATURE"), System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float value) ? value : 0.7f;
    }

    /// <summary>Sampler seed: <c>HARU122B_SEED</c>, else 1.</summary>
    private static int SamplerSeed()
    {
        return int.TryParse(Environment.GetEnvironmentVariable("HARU122B_SEED"), out int value) ? value : 1;
    }

    /// <summary>The character card: the text of the file named by <c>HARU122B_CARD_FILE</c> (UTF-8), else <c>HARU122B_CARD</c>, else a one-line default.</summary>
    private static string ReadCard()
    {
        string? file = Environment.GetEnvironmentVariable("HARU122B_CARD_FILE");
        return file is { Length: > 0 } ? File.ReadAllText(file, System.Text.Encoding.UTF8).Replace("\r\n", "\n") : Environment.GetEnvironmentVariable("HARU122B_CARD") ?? DefaultCard;
    }

    private static double FrameRms(float[] user, int start, int length)
    {
        if (start < 0 || start >= user.Length)
        {
            return 0;
        }
        double sum = 0;
        int n = Math.Min(length, user.Length - start);
        for (int i = 0; i < n; i++)
        {
            sum += (double)user[start + i] * user[start + i];
        }
        return Math.Sqrt(sum / length);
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
