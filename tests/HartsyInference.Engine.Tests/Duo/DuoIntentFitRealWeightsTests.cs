using System.Diagnostics;
using System.Globalization;
using System.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The released Duo Intent (Qwen3-VL-32B with the Duo adapter) opened through the fit route and driven on a fixed synthetic chat. Run only
/// as a GPU job (<c>.claude/run-outputs/duo-intent-fit-gpu-jobs.md</c>); skipped unless <c>DUO_INTENT_DIR</c> and <c>DUO_INTENT_ADAPTER_DIR</c> name
/// folders. Knobs: <c>DUO_INTENT_DEVICES</c> (<c>cuda:0+cuda:1</c>, <c>cuda:0</c>, <c>cpu</c>; default <c>cuda:0</c>), <c>DUO_INTENT_QUANT</c>
/// (decoder projections: <c>q8_0</c>, <c>q6_k</c>, <c>q5_k</c>, <c>q4_k</c>, <c>native</c>), <c>DUO_INTENT_HEAD</c> (<c>native</c> or a block type),
/// <c>DUO_INTENT_CACHE</c> (the converted-weight cache file; required with a block type), <c>DUO_INTENT_SPLIT</c> (layers per device, e.g.
/// <c>44,20</c>; default by free memory), <c>DUO_INTENT_CHUNKS</c> (default 10), <c>DUO_INTENT_MAX_TOKENS</c> (the session's KV limit, default 8192),
/// <c>DUO_INTENT_OUT</c> (a folder for the decisions TSV), <c>DUO_INTENT_CACHE_CASTS</c> (<c>1</c> keeps cached 16-bit casts of packed weights;
/// default off).</summary>
/// <remarks>The chat is synthetic (a fixed description, an aligned English utterance over the first chunks, frames of a moving square), so the
/// decisions show the model runs and how a quant moves them; they are not parity with upstream, and BF16 cannot run on this hardware to compare.</remarks>
[Trait("Category", "GpuIntegration")]
public sealed class DuoIntentFitRealWeightsTests(ITestOutputHelper output)
{
    private const string Description = "You are a friendly assistant in a live video call. Listen to the user and answer briefly when they ask you something.";
    private const string Utterance = "Hi there. Can you hear me? What colour is the square you can see?";

    /// <summary>Opens the Intent (timed), reports the split and the memory each device and the process hold, and runs one short text forward
    /// through the whole stack, so packed projections with their LoRA adjuncts run on the device.</summary>
    [IntentFact]
    public void Load_ReportsPlacementMemoryAndTime()
    {
        using Opened opened = Open();
        DuoIntentModel model = opened.Model;
        Report(opened, "after load");
        int[] ids = model.Tokens.Encode("<|im_start|>user\nHello, can you hear me?<|im_end|>\n<|im_start|>assistant\n");
        using Qwen3VlDecodeSession session = model.Chat.OpenSession(new Qwen3VlSessionOptions(InitialCapacity: 64, MaxTokens: 64, CaptureHiddenState: model.Manifest.HiddenStateLayer ?? 50));
        Stopwatch watch = Stopwatch.StartNew();
        float[] logits = session.ForwardLogits(ids, []);
        double prefill = watch.Elapsed.TotalMilliseconds;
        watch.Restart();
        int first = Qwen3VlDuoIntentForward.ArgMax(logits);
        float[] next = session.ForwardLogits([first], []);
        double step = watch.Elapsed.TotalMilliseconds;
        Assert.All(logits, v => Assert.True(float.IsFinite(v)));
        Assert.All(session.CapturedHiddenStates(0, ids.Length), v => Assert.True(float.IsFinite(v)));
        Line($"forward: {ids.Length}-token prefill {prefill:F0} ms, one decode step {step:F0} ms; first token {first} "
            + $"'{model.Tokens.Tokenizer.Decode([first])}', then {Qwen3VlDuoIntentForward.ArgMax(next)}");
        Report(opened, "after forward");
    }

    /// <summary>The protocol on the fixed synthetic chat: each chunk's decision (<c>&lt;speak&gt;</c> or <c>&lt;wait&gt;</c>), its source, the speak
    /// minus wait logit at the chunk's first forward, the committed text, time per chunk and decode tokens per second.</summary>
    [IntentFact]
    public void Generate_PrintsDecisionsAndSpeed()
    {
        using Opened opened = Open();
        DuoIntentModel model = opened.Model;
        int chunks = EnvInt("DUO_INTENT_CHUNKS", 10), maxTokens = EnvInt("DUO_INTENT_MAX_TOKENS", 8192);
        int speak = model.Manifest.Speak!.Value.Id, wait = model.Manifest.Wait.Id;

        List<Qwen3VlEncodedVision> encoded = [];
        List<DuoIntentVisual> visuals = [];
        List<Tensor> frames = [];
        try
        {
            for (int c = 0; c < chunks; c++)
            {
                Tensor[] chunkFrames = [.. Enumerable.Range(0, DuoIntentText.FramesPerChunk).Select(f => Frame(c * DuoIntentText.FramesPerChunk + f))];
                frames.AddRange(chunkFrames);
                (DuoIntentVisual visual, Qwen3VlEncodedVision vision) = model.EncodeChunk(chunkFrames);
                visuals.Add(visual);
                encoded.Add(vision);
            }
            using Qwen3VlDuoIntentForward forward = new(model.Chat, model.Manifest.HiddenStateLayer ?? 50, maxTokens);
            List<(int Tokens, double Ms, float Margin)> calls = [];
            float margin = float.NaN;
            forward.LogitsObserver = logits => margin = logits[speak] - logits[wait];
            TimedForward timed = new(forward, (tokens, ms) => calls.Add((tokens, ms, margin)));
            DuoIntentStream stream = new(timed, model.Tokens, model.Manifest.ChunkToken, Description,
                new DuoIntentStreamOptions(MaxIntentTokens: maxTokens));
            DuoUserToken[] user = DuoUserSpeech.AlignedTokens(model.Tokens, Utterance, Aligned(chunks), 0);
            int[][] bodies = DuoUserSpeech.TokenChunks(user, chunks);
            stream.Begin(new DuoIntentRequest(user, bodies, DuoUserSpeech.BodyTexts(model.Tokens, bodies), visuals), 0);

            StringBuilder tsv = new("chunk\tdecision\tsource\tfirst_margin\ttokens\tms\ttext\n");
            for (int c = 0; c < chunks; c++)
            {
                int before = calls.Count;
                Stopwatch watch = Stopwatch.StartNew();
                DuoIntentChunk? chunk = stream.Next(out string? reason);
                double ms = watch.Elapsed.TotalMilliseconds;
                if (chunk is null)
                {
                    Line($"chunk {c}: stream ended ({reason})");
                    break;
                }
                float first = calls.Count > before ? calls[before].Margin : float.NaN;
                string decision = chunk.Speak ? "<speak>" : "<wait>";
                string text = chunk.Text.Replace('\n', ' ').Replace('\t', ' ');
                Line($"chunk {chunk.GlobalIndex}: {decision} ({chunk.DecisionSource}{(chunk.GateApplied ? ", gated" : "")}) margin {first:F3} "
                    + $"{chunk.TokenIds.Length} tokens {ms:F0} ms | {text}");
                tsv.Append(CultureInfo.InvariantCulture, $"{chunk.GlobalIndex}\t{decision}\t{chunk.DecisionSource}\t{first:R}\t{chunk.TokenIds.Length}\t{ms:F1}\t{text}\n");
                Assert.All(chunk.Rows, v => Assert.True(float.IsFinite(v)));
            }
            (int Tokens, double Ms, float Margin)[] steps = [.. calls.Where(x => x.Tokens == 1)];
            double stepMs = steps.Length == 0 ? double.NaN : steps.Average(x => x.Ms);
            Line($"forwards {calls.Count}: {steps.Length} one-token steps at {stepMs:F0} ms ({1000 / stepMs:F2} tok/s); "
                + $"prefill segments {calls.Count - steps.Length}, {calls.Where(x => x.Tokens > 1).Sum(x => x.Tokens)} tokens in "
                + $"{calls.Where(x => x.Tokens > 1).Sum(x => x.Ms) / 1000:F1} s");
            Report(opened, "after the chat");
            if (Environment.GetEnvironmentVariable("DUO_INTENT_OUT") is { Length: > 0 } outDir)
            {
                Directory.CreateDirectory(outDir);
                string file = Path.Combine(outDir, $"decisions-{opened.Label}.tsv");
                File.WriteAllText(file, tsv.ToString());
                Line($"wrote {file}");
            }
        }
        finally
        {
            foreach (Qwen3VlEncodedVision v in encoded) v.Dispose();
            foreach (Tensor t in frames) t.Dispose();
        }
    }

    /// <summary>The words of <see cref="Utterance"/> spread evenly over the first 60% of <paramref name="chunks"/> chunks (0.708 s each), each word
    /// taking 85% of its slot; with the default 10 chunks they end near 4.2 s and the last four chunks follow the utterance.</summary>
    private static DuoAlignedItem[] Aligned(int chunks)
    {
        string[] words = Utterance.Split(' ');
        double slot = chunks * 708.0 * 0.6 / words.Length;
        return [.. words.Select((w, i) => new DuoAlignedItem(w, i * slot, i * slot + 0.85 * slot))];
    }

    /// <summary>Frame <paramref name="index"/> of a 24 fps clip: a grey gradient with a red square moving left to right, 96x72.</summary>
    private static Tensor Frame(int index)
    {
        const int H = 72, W = 96, Side = 20;
        Tensor t = new(new TensorShape(3, H, W), DType.F32);
        Span<float> s = t.AsSpan<float>();
        int x0 = index * 2 % (W - Side), y0 = (H - Side) / 2;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                bool inside = x >= x0 && x < x0 + Side && y >= y0 && y < y0 + Side;
                float grey = 0.3f + 0.4f * x / W;
                s[y * W + x] = inside ? 0.9f : grey;
                s[H * W + y * W + x] = inside ? 0.1f : grey;
                s[2 * H * W + y * W + x] = inside ? 0.1f : grey;
            }
        return t;
    }

    private Opened Open()
    {
        string intent = Environment.GetEnvironmentVariable("DUO_INTENT_DIR")!, adapter = Environment.GetEnvironmentVariable("DUO_INTENT_ADAPTER_DIR")!;
        string[] devices = (Environment.GetEnvironmentVariable("DUO_INTENT_DEVICES") is { Length: > 0 } d ? d : "cuda:0").Split('+');
        DType? quant = Precision(Environment.GetEnvironmentVariable("DUO_INTENT_QUANT"));
        DType? head = Precision(Environment.GetEnvironmentVariable("DUO_INTENT_HEAD"));
        string? cache = Environment.GetEnvironmentVariable("DUO_INTENT_CACHE");
        if ((quant is not null || head is not null) && string.IsNullOrWhiteSpace(cache))
            throw new InvalidOperationException("Set DUO_INTENT_CACHE to a file under the scratch folder; the default would write beside the release.");
        int[]? split = Environment.GetEnvironmentVariable("DUO_INTENT_SPLIT") is { Length: > 0 } s ? [.. s.Split(',').Select(int.Parse)] : null;
        List<IBackend> backends = [];
        try
        {
            foreach (string device in devices)
            {
                IBackend backend = BackendFactory.Create(device.Trim());
                // Every weight is preloaded where it fits; a cached 16-bit copy of a packed weight would spend the headroom the KV cache needs.
                // DUO_INTENT_CACHE_CASTS=1 keeps the casts (faster prefill while VRAM is spare), for an A/B without a new build.
                if (quant is not null && backend is not CpuBackend) backend.CacheWeightCasts = Environment.GetEnvironmentVariable("DUO_INTENT_CACHE_CASTS") == "1";
                backends.Add(backend);
            }
            string label = $"{(quant?.Name ?? "native").ToLowerInvariant()}-head-{(head?.Name ?? "native").ToLowerInvariant()}-{string.Join('+', devices)}"
                .Replace(':', '_');
            Line($"opening {intent} ({label}), cache {cache ?? "none"}");
            Stopwatch watch = Stopwatch.StartNew();
            DuoIntentModel model = DuoIntentModel.Open(intent, adapter, backends[0], new Qwen3VlChatModelOptions
            {
                ProjectionPrecision = quant, HeadPrecision = head, QuantCachePath = cache,
                ExtraStageBackends = backends.Count > 1 ? backends.Skip(1).ToList() : null, StageLayers = split,
            });
            Line($"open: {watch.Elapsed.TotalSeconds:F1} s");
            return new Opened(model, backends, label);
        }
        catch
        {
            foreach (IBackend b in backends) b.Dispose();
            throw;
        }
    }

    private void Report(Opened opened, string when)
    {
        if (opened.Model.Chat.Decoder.Placement is { } placement)
            Line($"{when}: split " + string.Join(" + ", placement.Stages.Select(s => $"{s.Backend.Capabilities.Name}[{s.StartLayer},{s.EndLayer})")));
        foreach (IBackend backend in opened.Backends)
        {
            DeviceMemoryUsage m = backend.GetDeviceMemoryUsage();
            Line($"{when}: {backend.Capabilities.Name} used {(m.TotalBytes - m.FreeBytes) / 1048576.0:F0} MiB of {m.TotalBytes / 1048576.0:F0}; "
                + $"weights {m.WeightBytes / 1048576.0:F0} MiB, activations {m.ActivationBytes / 1048576.0:F0} MiB");
        }
        using Process self = Process.GetCurrentProcess();
        string status = File.Exists("/proc/self/status")
            ? string.Join(", ", File.ReadAllLines("/proc/self/status").Where(l => l.StartsWith("VmHWM") || l.StartsWith("VmRSS") || l.StartsWith("RssAnon")
                || l.StartsWith("RssFile")).Select(l => System.Text.RegularExpressions.Regex.Replace(l, @"\s+", " ")))
            : $"working set {self.WorkingSet64 >> 20} MiB, peak {self.PeakWorkingSet64 >> 20} MiB";
        Line($"{when}: host {status}");
    }

    private static DType? Precision(string? name) =>
        string.IsNullOrWhiteSpace(name) || name.Trim().Equals("native", StringComparison.OrdinalIgnoreCase)
            ? null
            : GgufQuantCache.ResolveQuant(name) ?? throw new ArgumentException($"Unknown block type '{name}'.");

    private static int EnvInt(string name, int fallback) =>
        int.TryParse(Environment.GetEnvironmentVariable(name), out int v) && v > 0 ? v : fallback;

    private void Line(string text)
    {
        output.WriteLine(text);
        Console.WriteLine($"[DuoIntentFit] {text}");
    }

    /// <summary>The opened model and the backends it runs on (disposed after it).</summary>
    private sealed record Opened(DuoIntentModel Model, IReadOnlyList<IBackend> Backends, string Label) : IDisposable
    {
        public void Dispose()
        {
            Model.Dispose();
            foreach (IBackend b in Backends) b.Dispose();
        }
    }

    /// <summary>Times each forward (segment length, milliseconds) around the real one.</summary>
    private sealed class TimedForward(Qwen3VlDuoIntentForward inner, Action<int, double> record) : IDuoIntentForward
    {
        public int HiddenSize => inner.HiddenSize;

        public DuoIntentForwardResult Forward(int[] ids, IReadOnlyList<DuoIntentVisual> visuals, IReadOnlyList<int> selected)
        {
            Stopwatch watch = Stopwatch.StartNew();
            DuoIntentForwardResult result = inner.Forward(ids, visuals, selected);
            record(ids.Length, watch.Elapsed.TotalMilliseconds);
            return result;
        }

        public Qwen3VlSessionMark Mark() => inner.Mark();

        public void Rewind(Qwen3VlSessionMark mark) => inner.Rewind(mark);

        public void Reset() => inner.Reset();
    }

    /// <summary>Skipped (never passed) unless <c>DUO_INTENT_DIR</c> and <c>DUO_INTENT_ADAPTER_DIR</c> name existing folders.</summary>
    private sealed class IntentFactAttribute : FactAttribute
    {
        public IntentFactAttribute()
        {
            if (new[] { "DUO_INTENT_DIR", "DUO_INTENT_ADAPTER_DIR" }.Any(n => Environment.GetEnvironmentVariable(n) is not { Length: > 0 } p || !Directory.Exists(p)))
                Skip = "SKIPPED: DUO_INTENT_DIR or DUO_INTENT_ADAPTER_DIR is unset or missing; the released-weight Intent run did not happen.";
        }
    }
}
