using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer.Dsa;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Opt-in real-weight probe of the 35B-A3B qwen4exp GGUF on CUDA. It loads the checkpoint through <see cref="Qwen4SsmModel.Load"/>
/// (which reads the config with <see cref="Qwen4GgufConfig.Read"/>), runs greedy decoding over raw token ids, recomputes the logits at every
/// step, and records timings, device memory, the top-5 ids and logits per step, and the decoded ids. Every logit must be finite.</summary>
/// <remarks>Environment (nothing is committed; paths are never written into the repository):
/// <list type="bullet">
/// <item><c>QWEN4_GGUF_PATH</c>: shard 1 of the split GGUF (<c>*-00001-of-00003.gguf</c>); the other shards are found beside it.</item>
/// <item><c>QWEN4_IDS</c> or <c>QWEN4_IDS_FILE</c>: the prompt as raw token ids, comma or space separated.</item>
/// <item><c>QWEN4_TOKENS</c>: tokens to generate, default 32. With 1, only the prefill is timed and no per-token or tokens/s figure is reported.</item>
/// <item><c>QWEN4_PROBE_OUT</c>: JSON record path. A relative path is resolved against the repository root; missing folders are created. Optional.</item>
/// </list>
/// The test is skipped, with the reason, unless the shard path exists, the prompt is set and a CUDA device opens.</remarks>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4GgufCudaProbeTests
{
    private const string GgufVariable = "QWEN4_GGUF_PATH";
    private const string IdsVariable = "QWEN4_IDS";
    private const string IdsFileVariable = "QWEN4_IDS_FILE";
    private const string TokensVariable = "QWEN4_TOKENS";
    private const string OutVariable = "QWEN4_PROBE_OUT";
    private const string RepoMarker = "HartsyInference.sln";
    private const int DefaultTokens = 32;
    private const int TopCount = 5;
    private const int BytesPerMiB = 1024 * 1024;

    /// <summary>Runs the probe only when the shard path exists, the prompt is set and a CUDA device opens; otherwise the test is reported as skipped with the reason.</summary>
    private sealed class Qwen4GgufCudaFactAttribute : FactAttribute
    {
        public Qwen4GgufCudaFactAttribute()
        {
            string? path = Environment.GetEnvironmentVariable(GgufVariable);
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                Skip = $"SKIPPED: {GgufVariable} is unset or not an existing file; real-weight check did not run.";
            else if (RawPromptIds() is null)
                Skip = $"SKIPPED: set {IdsVariable} or {IdsFileVariable} (raw token ids) to run the Qwen4 probe; real-weight check did not run.";
            else if (!DeviceProbe.CudaReady)
                Skip = $"SKIPPED: no usable CUDA device or block-op PTX ({DeviceProbe.CudaFailure}); Qwen4 probe did not run.";
        }
    }

    [Qwen4GgufCudaFact]
    public void GreedyDecode_RealWeights_TopFiveAndTimings_AreFinite()
    {
        string ggufPath = Environment.GetEnvironmentVariable(GgufVariable)!;
        if (!Path.GetFileName(ggufPath).Contains("-00001-of-", StringComparison.Ordinal))
            throw new InvalidOperationException($"{GgufVariable} must name shard 1 (*-00001-of-NNNNN.gguf); the other shards are found beside it.");
        int[] prompt = ParseIds(RawPromptIds()!);
        int newTokens = ReadTokenCount();
        string? outPath = ResolveOutputPath();

        using IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());
        Qwen4Model.RequireQwen4Backend(backend);
        List<double> vramSamples = [];
        SampleVram(backend, vramSamples);

        Stopwatch load = Stopwatch.StartNew();
        using Qwen4SsmModel model = Qwen4SsmModel.Load(ggufPath, backend);
        double loadMs = load.Elapsed.TotalMilliseconds;
        SampleVram(backend, vramSamples);

        int vocab = model.VocabSize;
        if (prompt.Any(id => id < 0 || id >= vocab))
            throw new InvalidOperationException($"A prompt token id is outside the vocabulary (0..{vocab - 1}).");

        List<Qwen4ProbeStep> steps = new(newTokens);
        List<int> decoded = new(newTokens);
        int[] input = prompt;
        for (int step = 0; step < newTokens; step++)
        {
            // ForwardLastLogits runs the new ids against the carried state: the prefill once, then one token per step.
            long started = Stopwatch.GetTimestamp();
            float[] last = model.ForwardLastLogits(backend, input);
            double ms = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            SampleVram(backend, vramSamples);

            for (int i = 0; i < last.Length; i++)
            {
                if (!float.IsFinite(last[i]))
                    throw new InvalidOperationException($"Step {step}: logit {i} is {last[i]}; every logit must be finite.");
            }

            int[] topIds = DsaCompressedPool.TopK(last, TopCount);
            float[] topLogits = topIds.Select(i => last[i]).ToArray();
            int next = topIds[0];
            steps.Add(new Qwen4ProbeStep(step, prompt.Length + step, ms, next, topIds, topLogits));
            decoded.Add(next);
            input = [next];
        }

        double prefillMs = steps[0].Ms;
        // Each step after the prefill runs one new token against the carried per-layer state; only that mean is a per-token cost.
        double? msPerToken = newTokens > 1 ? steps.Skip(1).Average(s => s.Ms) : null;
        double? tokensPerSecond = msPerToken is double m ? 1000.0 / m : null;
        Qwen4ExpertResidency.Counters expertStats = model.ExpertCounters;
        string note = newTokens > 1
            ? $"per-token figures are the mean over the steps after the prefill, each one cached step; expert residency {expertStats.Hits} hits, {expertStats.Misses} uploads, {expertStats.Evictions} releases"
            : "one token: only the prefill is timed; no per-token or tokens/s figure is reported";

        Qwen4ProbeRecord record = new(
            Checkpoint: Path.GetFileName(ggufPath),
            Architecture: "qwen4exp",
            Backend: "CUDA ordinal 0 (CudaBackend)",
            PromptTokens: prompt.Length,
            NewTokens: newTokens,
            LoadMs: loadMs,
            PrefillMs: prefillMs,
            MsPerToken: msPerToken,
            TokensPerSecond: tokensPerSecond,
            Note: note,
            PromptIds: prompt,
            DecodedIds: [.. decoded],
            Steps: steps,
            Vram: VramReportOf(vramSamples),
            TimestampUtc: DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture));

        if (outPath is not null)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(outPath)!);
            JsonSerializerOptions options = new() { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
            File.WriteAllText(outPath, JsonSerializer.Serialize(record, options));
        }
    }

    /// <summary>Records the device's used memory in MiB as the backend reports it (total minus free). Called after each checkpoint of the run.</summary>
    private static void SampleVram(IBackend backend, List<double> samples)
    {
        (long free, long total) = backend.GetVramInfo();
        samples.Add((total - free) / (double)BytesPerMiB);
    }

    private static VramReport VramReportOf(List<double> samples) =>
        new("CudaBackend.GetVramInfo (total minus free, sampled after context open, load and each step)",
            BaselineMiB: samples[0], PeakMiB: samples.Max(), Samples: samples.Count);

    private static string? RawPromptIds()
    {
        string? inline = Environment.GetEnvironmentVariable(IdsVariable);
        if (!string.IsNullOrWhiteSpace(inline)) return inline;
        string? file = Environment.GetEnvironmentVariable(IdsFileVariable);
        return !string.IsNullOrWhiteSpace(file) ? File.ReadAllText(file) : null;
    }

    private static int[] ParseIds(string raw)
    {
        int[] ids = raw
            .Split([',', ' ', '\t', '\r', '\n', '[', ']'], StringSplitOptions.RemoveEmptyEntries)
            .Select(s => int.Parse(s, NumberStyles.Integer, CultureInfo.InvariantCulture))
            .ToArray();
        if (ids.Length == 0) throw new InvalidOperationException("The prompt holds no token ids.");
        return ids;
    }

    private static int ReadTokenCount()
    {
        string? raw = Environment.GetEnvironmentVariable(TokensVariable);
        if (string.IsNullOrWhiteSpace(raw)) return DefaultTokens;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) || n < 1)
            throw new InvalidOperationException($"{TokensVariable} must be a positive integer, got '{raw}'.");
        return n;
    }

    /// <summary>The output file: an absolute path as given, a relative one under the repository root. Null when unset.</summary>
    private static string? ResolveOutputPath()
    {
        string? raw = Environment.GetEnvironmentVariable(OutVariable);
        if (string.IsNullOrWhiteSpace(raw)) return null;
        return Path.IsPathRooted(raw) ? raw : Path.GetFullPath(Path.Combine(RepositoryRoot(), raw));
    }

    private static string RepositoryRoot()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, RepoMarker))) return dir.FullName;
        }
        throw new DirectoryNotFoundException($"No {RepoMarker} above the test assembly; set {OutVariable} to an absolute path.");
    }
}

/// <summary>One greedy step: the sequence length it recomputed, its time, the token it chose, and the top-5 ids and logits.</summary>
internal sealed record Qwen4ProbeStep(int Step, int SeqLen, double Ms, int Token, int[] Top5Ids, float[] Top5Logits);

/// <summary>Device memory in MiB from <c>GetVramInfo</c>. <c>BaselineMiB</c> is the first sample (after the context opens); <c>PeakMiB</c> the highest.</summary>
internal sealed record VramReport(string Source, double BaselineMiB, double PeakMiB, int Samples);

/// <summary>The JSON record of one probe run. Nothing in it is an absolute path: the checkpoint is named by its file name.</summary>
internal sealed record Qwen4ProbeRecord(
    string Checkpoint,
    string Architecture,
    string Backend,
    int PromptTokens,
    int NewTokens,
    double LoadMs,
    double PrefillMs,
    double? MsPerToken,
    double? TokensPerSecond,
    string Note,
    int[] PromptIds,
    int[] DecodedIds,
    IReadOnlyList<Qwen4ProbeStep> Steps,
    VramReport Vram,
    string TimestampUtc);
