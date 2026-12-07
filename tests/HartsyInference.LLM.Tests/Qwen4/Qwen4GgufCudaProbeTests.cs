using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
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
/// <item><c>QWEN4_PLACEMENT</c>: optional layer split, e.g. <c>cuda:0=0-26,cuda:1=26-40</c>: contiguous ranges from layer 0, each a CUDA
/// ordinal, the last stage also running lm_head. Unset: every layer on CUDA ordinal 0. A placement of two or more stages loads with
/// resident weights and needs one device per stage; a one-stage placement loads like the unset path.</item>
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
    private const string PlacementVariable = "QWEN4_PLACEMENT";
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
            else
            {
                // -1: a malformed placement is not skipped — the run fails with the parser's message.
                int needed = DevicesNeeded(Environment.GetEnvironmentVariable(PlacementVariable));
                if (needed >= 0 && DeviceProbe.CudaSkipReason(needed) is string reason) Skip = reason;
            }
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

        using ProbeDevices devices = new(CudaPtxDirectory.Resolve(), Environment.GetEnvironmentVariable(PlacementVariable));
        IBackend lastBackend = devices.Last;
        List<double>[] vramSamples = devices.NewSamples();
        devices.Sample(vramSamples);

        Stopwatch load = Stopwatch.StartNew();
        using Qwen4SsmModel model = devices.Placement is null
            ? Qwen4SsmModel.Load(ggufPath, lastBackend)
            : Qwen4SsmModel.Load(ggufPath, devices.Placement, new Qwen4LoadOptions { ResidentWeights = devices.Placement.Stages.Count > 1 });
        double loadMs = load.Elapsed.TotalMilliseconds;
        devices.Sample(vramSamples);

        int vocab = model.VocabSize;
        if (prompt.Any(id => id < 0 || id >= vocab))
            throw new InvalidOperationException($"A prompt token id is outside the vocabulary (0..{vocab - 1}).");

        List<Qwen4ProbeStep> steps = new(newTokens);
        List<int> decoded = new(newTokens);
        int[] input = prompt;
        for (int step = 0; step < newTokens; step++)
        {
            // ForwardLastLogits appends the new ids to the held sequence and reruns the trunk over all of it: the full recompute per step.
            long started = Stopwatch.GetTimestamp();
            float[] last = model.ForwardLastLogits(lastBackend, input);
            double ms = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            devices.Sample(vramSamples);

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
        // Each step after the prefill recomputes the whole sequence; only that mean is a per-token cost.
        double? msPerToken = newTokens > 1 ? steps.Skip(1).Average(s => s.Ms) : null;
        double? tokensPerSecond = msPerToken is double m ? 1000.0 / m : null;
        string note = newTokens > 1
            ? "per-token figures are the mean over the steps after the prefill, each a full recompute"
            : "one token: only the prefill is timed; no per-token or tokens/s figure is reported";

        Qwen4ProbeRecord record = new(
            Checkpoint: Path.GetFileName(ggufPath),
            Architecture: "qwen4exp",
            Backend: "CudaBackend",
            Placement: devices.Description,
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
            Devices: devices.Reports(vramSamples),
            TimestampUtc: DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture));

        if (outPath is not null)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(outPath)!);
            JsonSerializerOptions options = new() { WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
            File.WriteAllText(outPath, JsonSerializer.Serialize(record, options));
        }
    }

    /// <summary>One past the highest CUDA ordinal a placement names — the device count the skip check needs; one for an unset
    /// placement, -1 for a malformed one (the run then reports the parser's message instead of being skipped).</summary>
    private static int DevicesNeeded(string? placement)
    {
        try
        {
            return ParsePlacement(placement) is { } stages ? stages.Max(s => s.Ordinal) + 1 : 1;
        }
        catch (InvalidOperationException)
        {
            return -1;
        }
    }

    /// <summary>The stages of a <c>QWEN4_PLACEMENT</c> value, or null when unset. Each stage is <c>cuda:N=start-end</c> with
    /// non-negative N and layer ranges contiguous from 0.</summary>
    internal static (int Ordinal, int Start, int End)[]? ParsePlacement(string? placementRaw)
    {
        if (string.IsNullOrWhiteSpace(placementRaw)) return null;
        List<(int Ordinal, int Start, int End)> stages = [];
        int expected = 0;
        foreach (string part in placementRaw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string[] pair = part.Split('=');
            string[] range = pair.Length == 2 ? pair[1].Split('-') : [];
            int ordinal = -1, start = -1, end = -1;
            bool valid = pair.Length == 2
                && pair[0].StartsWith("cuda:", StringComparison.Ordinal)
                && int.TryParse(pair[0].AsSpan(5), NumberStyles.None, CultureInfo.InvariantCulture, out ordinal)
                && ordinal >= 0
                && range.Length == 2
                && int.TryParse(range[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out start)
                && int.TryParse(range[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out end)
                && start == expected
                && end > start;
            if (!valid)
            {
                throw new InvalidOperationException($"{PlacementVariable} stage '{part}' must be cuda:N=start-end, with ranges contiguous from layer {expected}.");
            }
            stages.Add((ordinal, start, end));
            expected = end;
        }
        return [.. stages];
    }

    /// <summary>Total device memory across the run's devices, sampled at the same points: the sum of each device's used MiB per sample.</summary>
    private static VramReport VramReportOf(List<double>[] samples)
    {
        int count = samples[0].Count;
        double[] total = new double[count];
        for (int s = 0; s < samples.Length; s++)
        {
            for (int i = 0; i < count; i++) total[i] += samples[s][i];
        }
        return new VramReport("CudaBackend.GetVramInfo (total minus free, summed over devices, sampled after context open, load and each step)",
            BaselineMiB: total[0], PeakMiB: total.Max(), Samples: count);
    }

    /// <summary>The CUDA backends one run uses, with their layer ranges. Unset placement: one card (ordinal 0) holds every layer. Set: each
    /// <c>cuda:N=start-end</c> stage gets its own device and backend.</summary>
    private sealed class ProbeDevices : IDisposable
    {
        private readonly string _ptx;
        private readonly List<IBackend> _opened = [];
        private readonly List<(string Device, string Name, IBackend Backend, string Layers)> _devices = [];

        public ProbeDevices(string ptx, string? placementRaw)
        {
            _ptx = ptx;
            if (string.IsNullOrWhiteSpace(placementRaw))
            {
                Last = Open(0, "all layers");
                Description = "cuda:0 (single device, all layers)";
                return;
            }
            (int Ordinal, int Start, int End)[] parsed = ParsePlacement(placementRaw)!;
            if (parsed.Select(s => s.Ordinal).Distinct().Count() != parsed.Length)
            {
                throw new InvalidOperationException($"{PlacementVariable} names a device twice; each stage needs its own device.");
            }
            List<LlmStage> stages = [];
            List<string> parts = [];
            try
            {
                foreach ((int ordinal, int start, int end) in parsed)
                {
                    IBackend backend = Open(ordinal, $"layers [{start},{end})");
                    stages.Add(new LlmStage(backend, start, end));
                    parts.Add($"cuda:{ordinal}[{start},{end})");
                }
            }
            catch
            {
                Dispose();
                throw;
            }
            Placement = new LlmPlacement(stages);
            Last = Placement.LastBackend;
            Description = "CUDA split: " + string.Join(" + ", parts) + ", lm_head on the last stage";
        }

        /// <summary>The placement to load, or null for a single device.</summary>
        public LlmPlacement? Placement { get; }

        /// <summary>The backend the final norm and lm_head run on: the only backend of a single device, the last stage's of a split.</summary>
        public IBackend Last { get; }

        /// <summary>The run's device layout, recorded in the JSON.</summary>
        public string Description { get; }

        public List<double>[] NewSamples() => [.. _devices.Select(_ => new List<double>())];

        /// <summary>Records each device's used memory in MiB as its backend reports it (total minus free).</summary>
        public void Sample(List<double>[] samples)
        {
            for (int i = 0; i < _devices.Count; i++)
            {
                (long free, long total) = _devices[i].Backend.GetVramInfo();
                samples[i].Add((total - free) / (double)BytesPerMiB);
            }
        }

        public IReadOnlyList<DeviceVramReport> Reports(List<double>[] samples) =>
            [.. _devices.Select((d, i) => new DeviceVramReport(d.Device, d.Name, d.Layers, samples[i][0], samples[i].Max(), samples[i].Count))];

        private IBackend Open(int ordinal, string layers)
        {
            string device = $"cuda:{ordinal}";
            if (_devices.Any(d => d.Device == device))
            {
                throw new InvalidOperationException($"{PlacementVariable} names {device} twice; each stage needs its own device.");
            }
            IBackend backend = new CudaBackend(ordinal, _ptx);
            _opened.Add(backend);
            _devices.Add((device, backend.Capabilities.DeviceName, backend, layers));
            return backend;
        }

        public void Dispose()
        {
            foreach (IBackend backend in _opened) backend.Dispose();
        }
    }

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

    [Fact]
    public void ParsePlacement_ReadsTheLabLayout()
    {
        (int Ordinal, int Start, int End)[]? stages = ParsePlacement("cuda:0=0-26,cuda:1=26-40");
        Assert.NotNull(stages);
        Assert.Equal(new[] { (0, 0, 26), (1, 26, 40) }, stages);
    }

    [Theory]
    [InlineData("cuda:x=0-40")]
    [InlineData("cuda:0=0-26,cuda:1=27-40")]
    [InlineData("cuda:-1=0-40")]
    [InlineData("cuda:0=5-3")]
    [InlineData("vulkan:0=0-40")]
    public void ParsePlacement_RefusesMalformedStages(string raw) =>
        Assert.Throws<InvalidOperationException>(() => ParsePlacement(raw));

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

/// <summary>One device's memory in MiB, with the driver-reported card name and the layers it holds (<c>all layers</c> on a single device).</summary>
internal sealed record DeviceVramReport(string Device, string Name, string Layers, double BaselineMiB, double PeakMiB, int Samples);

/// <summary>The JSON record of one probe run. Nothing in it is an absolute path: the checkpoint is named by its file name.</summary>
internal sealed record Qwen4ProbeRecord(
    string Checkpoint,
    string Architecture,
    string Backend,
    string Placement,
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
    IReadOnlyList<DeviceVramReport> Devices,
    string TimestampUtc);
