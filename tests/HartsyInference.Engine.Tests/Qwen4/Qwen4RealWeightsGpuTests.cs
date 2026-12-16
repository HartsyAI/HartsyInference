using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Moe;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Vision.Codec;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Qwen4;

/// <summary>The real qwen4exp GGUF through the engine's Text service, the path a user's request takes: the placement planner, a single device
/// with the routed experts behind the expert offload, or a layer split with per-stage offload. The model is loaded once per class, by a one-token
/// request with the requested device and placement.</summary>
/// <remarks>The probe fact then drives the loaded trunk with raw token ids and records, per step, the time and the top-20 ids, logits and
/// log-probabilities (and optionally every logit) to JSON, for comparison with another run or a reference (see
/// <c>tests/python-reference/qwen4/compare_probe.py</c>). The chat fact answers fixed prompts through <see cref="ITextService"/>, streamed and
/// one-shot, and the tokenizer fact checks the model's tokenizer against reference ids. Environment (paths are never written into the repository):
/// <list type="bullet">
/// <item><c>QWEN4_GGUF_PATH</c>: the GGUF (shard 1 of a split file; the others are found beside it). Unset or missing, every fact is
/// skipped, unless <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c>, which makes them fail.</item>
/// <item><c>QWEN4_DEVICE</c>: the device key, default <c>cuda:0</c>; <c>cuda:0+cuda:1</c> asks for the layer split.</item>
/// <item><c>QWEN4_PLACEMENT</c>: <c>auto</c>, <c>gpu</c>, <c>split</c> or <c>offload</c>, passed as <see cref="TextRequest.Placement"/>.</item>
/// <item><c>QWEN4_IDS</c> or <c>QWEN4_IDS_FILE</c>: the probe prompt as raw ids. Not needed with <c>QWEN4_FORCE_FROM</c>.</item>
/// <item><c>QWEN4_FORCE_FROM</c>: a probe or reference JSON; its prompt and its fed ids are teacher-forced, so two runs compare at the same
/// contexts.</item>
/// <item><c>QWEN4_TOKENS</c>: probe steps, default 32 (at most the forced ids' count when forcing).</item>
/// <item><c>QWEN4_DECODE</c>: <c>cached</c> (default, one new row per step) or <c>recompute</c> (the whole context each step).</item>
/// <item><c>QWEN4_WARM_PREFILL</c>: <c>1</c> runs one untimed prefill of the prompt before the timed one (cached decode only).</item>
/// <item><c>QWEN4_MAX_PASS_ROWS</c>: a cap on the rows of one trunk pass (<see cref="Qwen4Model.MaxPassRows"/>) for the probe and chat facts, so a
/// prefill runs 1 row at a time (the decode route), 8 on the small-m route, or unbounded when unset.</item>
/// <item><c>QWEN4_PROBE_OUT</c>, <c>QWEN4_LOGITS_OUT</c>, <c>QWEN4_CHAT_OUT</c>: the probe JSON, every step's logits as little-endian F32
/// <c>[steps, vocab]</c>, and the chat report. Relative paths resolve against the repository root.</item>
/// <item><c>QWEN4_CHAT_TOKENS</c>: the reply limit per chat prompt, default 160.</item>
/// <item><c>QWEN4_TOKENIZE_REF</c>, <c>QWEN4_TOKENIZE_OUT</c>: the tokenizer fact's reference ids (written by
/// <c>llamacpp_reference.py --tokenize</c>) and its per-case report.</item>
/// </list>
/// Knobs such as TF32 come from <c>HARTSY_GPU_TEST_KNOBS</c>, whose value is recorded.</remarks>
[Trait("Category", "GpuIntegration")]
[Trait("Category", "Integration")]
public sealed class Qwen4RealWeightsGpuTests(Qwen4RealWeightsGpuTests.LoadedModel loaded, ITestOutputHelper output)
    : IClassFixture<Qwen4RealWeightsGpuTests.LoadedModel>
{
    private const string Architecture = "qwen4exp";
    private const int TopCount = 20;
    private const int DefaultProbeTokens = 32;
    private const int DefaultChatTokens = 160;
    private const string RepoMarker = "HartsyInference.sln";
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        Converters = { new JsonStringEnumConverter() },
    };

    [Qwen4RealWeightsFact(needsProbePrompt: true)]
    public async Task Probe_RawIds_RecordsTopLogitsAndTimings()
    {
        LoadInfo load = await loaded.EnsureLoadedAsync();
        ProbeInput input = ProbeInput.Read();
        bool recompute = ReadDecodeMode();
        string? outPath = ResolveOutput("QWEN4_PROBE_OUT");
        string? logitsPath = ResolveOutput("QWEN4_LOGITS_OUT");

        TextDeviceSlot slot = loaded.Slot();
        Qwen4SsmModel model = (Qwen4SsmModel)slot.SsmModel!.Model;
        using PassRowsScope passRows = new(model.Trunk);
        IBackend backend = slot.Backend!;
        IBackend[] stageBackends = StageBackends(slot);
        int vocab = model.VocabSize;
        if (input.Prompt.Any(id => id < 0 || id >= vocab) || (input.Forced?.Any(id => id < 0 || id >= vocab) ?? false))
            throw new InvalidOperationException($"A token id is outside the vocabulary (0..{vocab - 1}).");
        int steps = input.Forced is null ? input.Tokens : Math.Min(input.Tokens, input.Forced.Count);
        long[] peakUsed = new long[stageBackends.Length];

        // 0 profiles the prefill on its own table, then the steps after it.
        int profileFrom = ReadPositive("QWEN4_PROFILE_FROM", 1, allowZero: true);
        // Rows each step after the prefill feeds (a speculative verify pass is several); the extra rows are prompt tokens, so only the timing
        // of such a pass is meaningful, not its logits.
        int stepRows = ReadPositive("QWEN4_STEP_ROWS", 1);
        string? prefillStages = null;
        if (StageProfiler.Enabled) StageProfiler.Counters = HartsyInference.Cuda.DriverCounters.Snapshot;
        List<ProbeStep> records = new(steps);
        List<int> decoded = new(steps);
        List<int> fed = new(steps);
        List<int> context = [.. input.Prompt];
        using FileStream? logitsFile = logitsPath is null ? null : new FileStream(logitsPath, FileMode.Create, FileAccess.Write, FileShare.Read);
        try
        {
            model.ResetState();
            if (!recompute && Environment.GetEnvironmentVariable("QWEN4_WARM_PREFILL") == "1")
            {
                // A warm measurement: one untimed prefill of the same prompt first (weight casts, modules, pools), then a fresh sequence.
                model.ReserveContext(input.Prompt.Length, steps, backend);
                model.ForwardLastLogits(backend, input.Prompt);
                model.ResetState();
                if (StageProfiler.Enabled) StageProfiler.Reset();
            }
            // As the generation pipeline does: the sequence's caches are sized for its prompt and steps before the prefill.
            if (!recompute) model.ReserveContext(input.Prompt.Length, steps * stepRows, backend);
            int[] next = input.Prompt;
            for (int step = 0; step < steps; step++)
            {
                // With diagnostics.stageProfile on, the table covers the steps from QWEN4_PROFILE_FROM (default 1, the first after the prefill).
                if (step == profileFrom) StageProfiler.Reset();
                long started = Stopwatch.GetTimestamp();
                float[] logits;
                if (recompute)
                {
                    model.ResetState();
                    logits = model.ForwardLastLogits(backend, context);
                }
                else
                {
                    logits = model.ForwardLastLogits(backend, next);
                }
                double ms = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                if (step == 0 && profileFrom == 0 && StageProfiler.Enabled)
                {
                    prefillStages = StageTable();
                    StageProfiler.Reset();
                }
                SampleUsed(stageBackends, peakUsed);
                for (int i = 0; i < logits.Length; i++)
                {
                    if (!float.IsFinite(logits[i]))
                        throw new InvalidOperationException($"Step {step}: logit {i} is {logits[i]}; every logit must be finite.");
                }
                logitsFile?.Write(MemoryMarshal.AsBytes(logits.AsSpan()));
                records.Add(TopOf(step, context.Count, ms, logits));
                int argmax = records[^1].TopIds[0];
                int append = input.Forced is null ? argmax : input.Forced[step];
                decoded.Add(argmax);
                fed.Add(append);
                context.Add(append);
                // The extra rows take prompt tokens, so they route to experts of their own as a real draft would.
                next = [append, .. Enumerable.Range(1, stepRows - 1).Select(extra => input.Prompt[(step * stepRows + extra) % input.Prompt.Length])];
                for (int extra = 1; extra < stepRows; extra++) context.Add(next[extra]);
            }
        }
        finally
        {
            // The chat fact shares this model; it starts from a clean sequence either way.
            model.ResetState();
            StageProfiler.Counters = null;
        }

        double prefillMs = records[0].Ms;
        double? msPerToken = steps > 1 ? records.Skip(1).Average(s => s.Ms) : null;
        ProbeRecord record = new(
            Checkpoint: Path.GetFileName(load.Path), Architecture: Architecture, Device: load.Device,
            PlacementRequested: load.PlacementRequested, Placement: load.Placement, Stages: load.Stages,
            Decode: recompute ? "recompute" : "cached", ForcedFrom: input.ForcedFrom, Knobs: Environment.GetEnvironmentVariable("HARTSY_GPU_TEST_KNOBS"),
            GpusBeforeLoad: load.GpusBeforeLoad, GpusAfterLoad: load.GpusAfterLoad, LoadMs: load.LoadMs,
            PromptTokens: input.Prompt.Length, NewTokens: steps, PrefillMs: prefillMs, MsPerToken: msPerToken,
            TokensPerSecond: msPerToken is double m ? 1000.0 / m : null,
            Note: recompute
                ? "each step recomputes the whole context from a fresh state; ms_per_token is not a decode cost"
                : "the first step is the prefill; ms_per_token is the mean of the cached single-token steps after it",
            Vocab: vocab, LogitsFile: logitsPath is null ? null : Path.GetFileName(logitsPath),
            PromptIds: input.Prompt, DecodedIds: [.. decoded], FedIds: [.. fed], Steps: records,
            StagePeakUsedMib: [.. peakUsed.Select(static b => b / (double)(1 << 20))], Offload: OffloadReports(slot),
            TimestampUtc: DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture));
        string json = JsonSerializer.Serialize(record, JsonOptions);
        if (outPath is not null) File.WriteAllText(outPath, json);
        output.WriteLine($"Qwen4 probe on {load.Device} ({record.Decode}): load {load.LoadMs / 1000:F1} s, prefill {prefillMs:F0} ms, "
            + $"{(msPerToken is double t ? $"{t:F1} ms/token" : "one step")}; decoded {string.Join(',', decoded)}");
        foreach (OffloadReport offload in record.Offload) output.WriteLine($"offload: {offload.Description}");
        output.WriteLine($"step graphs: {model.Trunk.StepGraphStats}");
        if (prefillStages is not null)
        {
            string stages = $"stage profile of the {input.Prompt.Length}-token prefill (the scopes sync, so totals run slower than unprofiled):"
                + Environment.NewLine + prefillStages;
            output.WriteLine(stages);
            if (outPath is not null) File.WriteAllText(Path.ChangeExtension(outPath, ".prefill.stages.tsv"), stages);
        }
        int decodeFrom = Math.Max(1, profileFrom);
        if (StageProfiler.Enabled && steps > decodeFrom)
        {
            string stages = $"stage profile over the {steps - decodeFrom} step(s) from step {decodeFrom} (the scopes sync, so totals run slower than unprofiled):"
                + Environment.NewLine + StageTable();
            output.WriteLine(stages);
            if (outPath is not null) File.WriteAllText(Path.ChangeExtension(outPath, ".stages.tsv"), stages);
        }

        Assert.Equal(steps, records.Count);
    }

    [Qwen4RealWeightsFact(needsProbePrompt: false)]
    public async Task Chat_ThroughTextService_AnswersStreamedAndOneShot()
    {
        LoadInfo load = await loaded.EnsureLoadedAsync();
        using PassRowsScope passRows = new(((Qwen4SsmModel)loaded.Slot().SsmModel!.Model).Trunk);
        int maxTokens = ReadPositive("QWEN4_CHAT_TOKENS", DefaultChatTokens);
        string? outPath = ResolveOutput("QWEN4_CHAT_OUT");
        StringBuilder report = new();
        report.AppendLine($"Qwen4 chat through TextService on {load.Device} (placement requested: {load.PlacementRequested ?? "default"}; "
            + $"planned: {load.Placement?.Mode.ToString() ?? "none"}); load {load.LoadMs / 1000:F1} s");

        // Every reply is recorded before any check fails the fact, so a failing run still leaves its report.
        List<string> failures = [];

        // A factual answer with thinking off: the one content check, which a broken trunk or tokenizer fails.
        TextResult capital = await Ask(load, maxTokens, report, failures, "thinking off",
            [User("What is the capital city of Australia? Answer in one short sentence.")], thinking: false);
        if (!capital.Text.Contains("Canberra", StringComparison.OrdinalIgnoreCase)) failures.Add("thinking off: the reply does not name Canberra");

        await Ask(load, maxTokens, report, failures, "thinking on",
            [User("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?")], thinking: true);
        await Ask(load, maxTokens, report, failures, "multi-turn with a system prompt",
            [User("Name one primary colour."), new TextMessage { Role = TextRole.Assistant, Content = "Red." }, User("Name a different one.")],
            thinking: false, system: "You are terse. Answer in at most five words.");

        // The streamed route the CLI and the API take: the pieces must add up to the reply.
        TextRequest streamed = Request(load, maxTokens, [User("Count from one to five in words, separated by commas.")], thinking: false, null);
        StringBuilder pieces = new();
        string? final = null;
        int chunks = 0;
        Stopwatch clock = Stopwatch.StartNew();
        await foreach (TextChunk chunk in loaded.Engine.Text.StreamAsync(load.Spec, streamed))
        {
            if (chunk.Kind == TextChunkKind.Chunk && chunk.Text is { Length: > 0 } piece)
            {
                pieces.Append(piece);
                chunks++;
            }
            else if (chunk.Kind == TextChunkKind.Result)
            {
                final = chunk.Text;
            }
        }
        clock.Stop();
        // StreamAsync always ends with a Result chunk holding the reply, so a missing one is a failure, like a mismatch.
        bool same = final is not null && string.Equals(final.Trim(), pieces.ToString().Trim(), StringComparison.Ordinal);
        report.AppendLine($"--- streamed: {chunks} pieces in {clock.Elapsed.TotalSeconds:F1} s; "
            + (final is null ? "no final result chunk" : same ? "the pieces equal the final text" : "the final text differs from the pieces"));
        report.AppendLine(pieces.ToString());
        if (final is not null && !same) report.AppendLine($"[final] {final}");
        report.AppendLine(GpuMemory.Query());
        foreach (OffloadReport offload in OffloadReports(loaded.Slot())) report.AppendLine($"offload: {offload.Description}");
        if (chunks == 0) failures.Add("the stream produced no text pieces");
        if (final is null) failures.Add("the stream ended without a result chunk");
        else if (!same) failures.Add("the stream's result text differs from its pieces");
        report.AppendLine(failures.Count == 0 ? "checks: all passed" : "checks failed: " + string.Join("; ", failures));
        output.WriteLine(report.ToString());
        if (outPath is not null) File.WriteAllText(outPath, report.ToString());

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>An image question through <see cref="ITextService"/>, the route the CLI's <c>-i</c> and the API's image parts take: the mmproj
    /// beside the GGUF must have loaded and the reply must not be empty; with <c>QWEN4_IMAGE_EXPECT</c> it must also contain that text.
    /// <c>QWEN4_IMAGE</c> is a PNG; <c>QWEN4_IMAGE_OUT</c> receives the report.</summary>
    [Qwen4RealWeightsFact(needsProbePrompt: false, requiredVariable: "QWEN4_IMAGE")]
    public async Task ImageChat_ThroughTextService_AnswersAboutTheImage()
    {
        LoadInfo load = await loaded.EnsureLoadedAsync();
        int maxTokens = ReadPositive("QWEN4_CHAT_TOKENS", DefaultChatTokens);
        string imagePath = Environment.GetEnvironmentVariable("QWEN4_IMAGE") ?? throw new InvalidOperationException("QWEN4_IMAGE is unset.");
        DecodedPng png = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(imagePath));
        ImageData image = new() { Rgb = png.Rgb, Width = png.Width, Height = png.Height };
        string? vision = loaded.Slot().VisionPath;
        StringBuilder report = new();
        report.AppendLine($"Qwen4 image chat through TextService on {load.Device} with tower '{(vision is null ? "none" : Path.GetFileName(vision))}'; "
            + $"image {Path.GetFileName(imagePath)} {png.Width}x{png.Height}");
        List<string> failures = [];
        try
        {
            if (vision is null) failures.Add("no mmproj sidecar loaded beside the GGUF");
            else
            {
                TextMessage question = new() { Role = TextRole.User, Content = "What is in this image? Answer in one sentence.", Images = [image] };
                TextResult answer = await Ask(load, maxTokens, report, failures, "image, thinking off", [question], thinking: false);
                if (Environment.GetEnvironmentVariable("QWEN4_IMAGE_EXPECT") is { Length: > 0 } expect
                    && !answer.Text.Contains(expect, StringComparison.OrdinalIgnoreCase))
                {
                    failures.Add($"the reply does not mention '{expect}'");
                }
                // A text-only turn after the image, with no image in it, so the tower is not encoded again: the expert cache refills after the
                // tower is freed, and this turn's decode rate shows that cost.
                TextMessage text = new() { Role = TextRole.User, Content = "Name three primary colours, one per line." };
                await Ask(load, maxTokens, report, failures, "next text turn, thinking off", [text], thinking: false);
            }
        }
        catch (Exception ex)
        {
            // The report must survive a failed turn: a refused upload is the result this test exists to record.
            failures.Add($"the turn threw {ex.GetType().Name}: {ex.Message}");
        }
        report.AppendLine(GpuMemory.Query());
        report.AppendLine(failures.Count == 0 ? "checks: all passed" : "checks failed: " + string.Join("; ", failures));
        output.WriteLine(report.ToString());
        if (ResolveOutput("QWEN4_IMAGE_OUT") is { } outPath) File.WriteAllText(outPath, report.ToString());

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>Two images in one process, each in its own request, then a text turn: the tower loads, frees and loads again. That is the case that
    /// failed on main (the second upload found 1,798 MB free and failed). <c>QWEN4_IMAGE2</c> is the second PNG, the first again when unset;
    /// with <c>QWEN4_IMAGE_EXPECT</c> the first reply must contain that text, and the second reply <c>QWEN4_IMAGE2_EXPECT</c> (or that text when
    /// unset). Its log lines give each load's evictions and upload.</summary>
    [Qwen4RealWeightsFact(needsProbePrompt: false, requiredVariable: "QWEN4_IMAGE")]
    public async Task ImageChat_TwoImagesInOneProcess_ThenText()
    {
        LoadInfo load = await loaded.EnsureLoadedAsync();
        int maxTokens = ReadPositive("QWEN4_CHAT_TOKENS", DefaultChatTokens);
        string firstPath = Environment.GetEnvironmentVariable("QWEN4_IMAGE") ?? throw new InvalidOperationException("QWEN4_IMAGE is unset.");
        string secondPath = Environment.GetEnvironmentVariable("QWEN4_IMAGE2") is { Length: > 0 } two ? two : firstPath;
        // An optional third image, for runs that check whether the memory held after each image grows with the count.
        string? thirdPath = Environment.GetEnvironmentVariable("QWEN4_IMAGE3") is { Length: > 0 } three ? three : null;
        string? vision = loaded.Slot().VisionPath;
        StringBuilder report = new();
        report.AppendLine($"Qwen4 two images in one process through TextService on {load.Device} with tower "
            + $"'{(vision is null ? "none" : Path.GetFileName(vision))}'; images {Path.GetFileName(firstPath)} then {Path.GetFileName(secondPath)}");
        List<string> failures = [];
        // Each turn runs on its own: a failed image is recorded and the conversation goes on to the next turn. The driver's reading before and
        // after each turn shows what a failure left on the device.
        async Task Turn(string label, Func<Task> run)
        {
            report.AppendLine($"driver before {label}: {GpuMemory.Query()}");
            try
            {
                await run();
            }
            catch (Exception ex)
            {
                failures.Add($"{label} threw {ex.GetType().Name}: {ex.Message}");
            }
            report.AppendLine($"driver after {label}: {GpuMemory.Query()}");
        }

        if (vision is null) failures.Add("no mmproj sidecar loaded beside the GGUF");
        else
        {
            string? expectFirst = Environment.GetEnvironmentVariable("QWEN4_IMAGE_EXPECT");
            // The second image has its own expected text when it is a different picture; otherwise the first's applies to it too.
            string? expectSecond = Environment.GetEnvironmentVariable("QWEN4_IMAGE2_EXPECT") ?? expectFirst;
            string? expectThird = Environment.GetEnvironmentVariable("QWEN4_IMAGE3_EXPECT") ?? expectFirst;
            // The pictures take turns in order: QWEN4_IMAGE_TURNS image turns (default: one per picture given), cycling through them, so a long run
            // reuses the same pictures and each turn's driver reading shows what the images left behind.
            List<(string Path, string? Expect)> pictures = [(firstPath, expectFirst), (secondPath, expectSecond)];
            if (thirdPath is not null) pictures.Add((thirdPath, expectThird));
            int imageTurns = ReadPositive("QWEN4_IMAGE_TURNS", pictures.Count);
            for (int turn = 1; turn <= imageTurns; turn++)
            {
                (string path, string? expect) = pictures[(turn - 1) % pictures.Count];
                await Turn($"image {turn}", async () =>
                {
                    DecodedPng png = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(path));
                    ImageData image = new() { Rgb = png.Rgb, Width = png.Width, Height = png.Height };
                    TextMessage question = new()
                    {
                        Role = TextRole.User, Content = "What is in this image? Answer in one sentence.", Images = [image],
                    };
                    TextResult answer = await Ask(load, maxTokens, report, failures, $"image {turn}, thinking off", [question], thinking: false);
                    if (expect is { Length: > 0 } && !answer.Text.Contains(expect, StringComparison.OrdinalIgnoreCase))
                        failures.Add($"image {turn}: the reply does not mention '{expect}'");
                });
            }
            await Turn("text turn after the images", async () =>
            {
                TextMessage text = new() { Role = TextRole.User, Content = "Name three primary colours, one per line." };
                await Ask(load, maxTokens, report, failures, "text turn after the images, thinking off", [text], thinking: false);
            });
        }
        report.AppendLine(GpuMemory.Query());
        report.AppendLine(failures.Count == 0 ? "checks: all passed" : "checks failed: " + string.Join("; ", failures));
        output.WriteLine(report.ToString());
        if (ResolveOutput("QWEN4_IMAGE_OUT") is { } outPath) File.WriteAllText(outPath, report.ToString());

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>Round 13 of the reserve design, through TextService: a text turn before any image (a), twenty images in a row (b), one image,
    /// the quiet period and text turns after it (c), and cycles of image, quiet period and text turn, each release followed by an image (d).
    /// Every image must answer and name its picture. Each turn's driver reading is printed; the decode rate with the completion tokens.</summary>
    [Qwen4RealWeightsFact(needsProbePrompt: false, requiredVariable: "QWEN4_IMAGE")]
    public async Task ImageChat_IdleReleaseRounds()
    {
        LoadInfo load = await loaded.EnsureLoadedAsync();
        int maxTokens = ReadPositive("QWEN4_CHAT_TOKENS", DefaultChatTokens);
        string firstPath = Environment.GetEnvironmentVariable("QWEN4_IMAGE") ?? throw new InvalidOperationException("QWEN4_IMAGE is unset.");
        string secondPath = Environment.GetEnvironmentVariable("QWEN4_IMAGE2") is { Length: > 0 } two ? two : firstPath;
        string? expectFirst = Environment.GetEnvironmentVariable("QWEN4_IMAGE_EXPECT");
        string? expectSecond = Environment.GetEnvironmentVariable("QWEN4_IMAGE2_EXPECT") ?? expectFirst;
        int idleSeconds = ReadPositive("QWEN4_IDLE_SECONDS", 65);
        int cycles = ReadPositive("QWEN4_CYCLES", 10);
        string? vision = loaded.Slot().VisionPath;
        StringBuilder report = new();
        report.AppendLine($"Qwen4 idle-release rounds through TextService on {load.Device} with tower "
            + $"'{(vision is null ? "none" : Path.GetFileName(vision))}'; pictures {Path.GetFileName(firstPath)} and {Path.GetFileName(secondPath)}; "
            + $"quiet period {idleSeconds} s; {cycles} cycles; up to {maxTokens} tokens a reply");
        List<string> failures = [];
        if (vision is null) failures.Add("no mmproj sidecar loaded beside the GGUF");

        // Every turn here is timed, so every reply must carry at least this many tokens, or the decode rate is not comparable.
        const int timedTurnTokens = 64;
        IBackend backend = loaded.Slot().Backend!;

        async Task<TextResult?> Turn(string label, Func<Task<TextResult>> run)
        {
            report.AppendLine($"before {label}: driver {GpuMemory.Query()}; {PoolLine(backend)}");
            TextResult? result = null;
            try
            {
                result = await run();
            }
            catch (Exception ex)
            {
                failures.Add($"{label} threw {ex.GetType().Name}: {ex.Message}");
            }
            if (result is not null && result.CompletionTokens < timedTurnTokens)
                failures.Add($"{label} produced {result.CompletionTokens} tokens, under the {timedTurnTokens} a timed turn needs");
            report.AppendLine($"after {label}: {result?.CompletionTokens ?? 0} tokens; driver {GpuMemory.Query()}; {PoolLine(backend)}");
            return result;
        }

        static string PoolLine(IBackend device)
        {
            DeviceMemoryUsage usage = device.GetDeviceMemoryUsage();
            return $"pool reserved {usage.PoolReservedBytes >> 20} MiB, pool used {usage.PoolUsedBytes >> 20} MiB, "
                + $"driver free {usage.FreeBytes >> 20} MiB";
        }

        async Task<TextResult?> ImageTurn(string label, int picture)
        {
            string path = picture % 2 == 0 ? firstPath : secondPath;
            string? expect = picture % 2 == 0 ? expectFirst : expectSecond;
            return await Turn(label, async () =>
            {
                DecodedPng png = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(path));
                ImageData image = new() { Rgb = png.Rgb, Width = png.Width, Height = png.Height };
                TextMessage question = new()
                {
                    Role = TextRole.User, Content = "Describe this image in detail: its shapes, colours and layout. Write at least five sentences.",
                    Images = [image],
                };
                TextResult answer = await Ask(load, maxTokens, report, failures, $"{label}, thinking off", [question], thinking: false);
                if (expect is { Length: > 0 } && !answer.Text.Contains(expect, StringComparison.OrdinalIgnoreCase))
                    failures.Add($"{label}: the reply does not mention '{expect}'");
                return answer;
            });
        }

        Task<TextResult?> TextTurn(string label) => Turn(label, () => Ask(load, maxTokens, report, failures,
            $"{label}, thinking off", [User("Write a numbered list of forty short facts about the sea, one per line.")], thinking: false));

        static double Decode(TextResult r) =>
            r.CompletionTokens > 1 && r.DecodeMilliseconds > 0 ? (r.CompletionTokens - 1) / (r.DecodeMilliseconds / 1000) : 0;
        static double Median(IReadOnlyList<double> values)
        {
            if (values.Count == 0) return 0;
            double[] sorted = [.. values.OrderBy(static v => v)];
            int mid = sorted.Length / 2;
            return sorted.Length % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
        }

        if (vision is not null)
        {
            // a. a text turn before any image: the decode the later turns are read against.
            TextResult? baseline = await TextTurn("a. text turn before any image");
            double baselineRate = baseline is null ? 0 : Decode(baseline);

            // b. twenty images in a row: the tower reserves on the first and stays resident for the rest.
            List<double> twentyRates = [];
            for (int i = 1; i <= 20; i++)
            {
                TextResult? answer = await ImageTurn($"b. image {i} of 20", i - 1);
                if (answer is not null) twentyRates.Add(Decode(answer));
            }
            report.AppendLine($"b. median image decode over 20 images in a row: {Median(twentyRates):F2} tok/s "
                + $"(min {(twentyRates.Count > 0 ? twentyRates.Min() : 0):F2}, max {(twentyRates.Count > 0 ? twentyRates.Max() : 0):F2})");

            // c. one image, the quiet period, then three text turns: the first text turn after the quiet period gives the reservation back.
            await ImageTurn("c. image before the quiet period", 0);
            report.AppendLine($"c. quiet period of {idleSeconds} s begins");
            await Task.Delay(TimeSpan.FromSeconds(idleSeconds));
            List<double> afterRates = [];
            for (int t = 1; t <= 3; t++)
            {
                TextResult? answer = await TextTurn($"c. text turn {t} after the quiet period");
                if (answer is not null) afterRates.Add(Decode(answer));
            }
            report.AppendLine($"c. median text decode after the release: {Median(afterRates):F2} tok/s, "
                + $"against {baselineRate:F2} tok/s before any image (a)");

            // d. cycles of image, quiet period, text turn (the release), with the next image reserving again.
            List<double> cycleRates = [];
            for (int k = 1; k <= cycles; k++)
            {
                TextResult? answer = await ImageTurn($"d. cycle {k} image", k - 1);
                if (answer is not null) cycleRates.Add(Decode(answer));
                await Task.Delay(TimeSpan.FromSeconds(idleSeconds));
                await TextTurn($"d. cycle {k} text turn (the release)");
            }
            report.AppendLine($"d. median image decode over {cycles} cycles: {Median(cycleRates):F2} tok/s");
        }
        report.AppendLine(GpuMemory.Query());
        report.AppendLine(failures.Count == 0 ? "checks: all passed" : "checks failed: " + string.Join("; ", failures));
        output.WriteLine(report.ToString());
        if (ResolveOutput("QWEN4_IDLE_OUT") is { } outPath) File.WriteAllText(outPath, report.ToString());

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>The warm baseline for the release, in one process: two untimed text turns to warm the expert cache, three timed text turns (the
    /// baseline), one image (the reservation), the quiet period, then three timed text turns after the release. Every timed turn is 160 tokens by
    /// default and at least 64, or the test fails; each turn's driver and pool readings are printed.</summary>
    [Qwen4RealWeightsFact(needsProbePrompt: false, requiredVariable: "QWEN4_IMAGE")]
    public async Task ImageChat_WarmBaselineThenRelease()
    {
        LoadInfo load = await loaded.EnsureLoadedAsync();
        int tokens = ReadPositive("QWEN4_CHAT_TOKENS", 160);
        const int timedTurnTokens = 64;
        string imagePath = Environment.GetEnvironmentVariable("QWEN4_IMAGE") ?? throw new InvalidOperationException("QWEN4_IMAGE is unset.");
        string? expect = Environment.GetEnvironmentVariable("QWEN4_IMAGE_EXPECT");
        int idleSeconds = ReadPositive("QWEN4_IDLE_SECONDS", 65);
        string? vision = loaded.Slot().VisionPath;
        IBackend backend = loaded.Slot().Backend!;
        StringBuilder report = new();
        report.AppendLine($"Warm baseline, one image, release, then text, through TextService on {load.Device}; tower "
            + $"'{(vision is null ? "none" : Path.GetFileName(vision))}'; {tokens} tokens a reply; quiet period {idleSeconds} s");
        List<string> failures = [];
        if (vision is null) failures.Add("no mmproj sidecar loaded beside the GGUF");

        async Task<TextResult?> Turn(string label, Func<Task<TextResult>> run)
        {
            report.AppendLine($"before {label}: driver {GpuMemory.Query()}; {PoolLine(backend)}");
            TextResult? result = null;
            try
            {
                result = await run();
            }
            catch (Exception ex)
            {
                failures.Add($"{label} threw {ex.GetType().Name}: {ex.Message}");
            }
            if (result is not null && result.CompletionTokens < timedTurnTokens)
                failures.Add($"{label} produced {result.CompletionTokens} tokens, under the {timedTurnTokens} a timed turn needs");
            double rate = result is null ? 0 : Decode(result);
            report.AppendLine($"after {label}: {result?.CompletionTokens ?? 0} tokens, {rate:F2} tok/s after the first; "
                + $"driver {GpuMemory.Query()}; {PoolLine(backend)}");
            return result;
        }

        static string PoolLine(IBackend device)
        {
            DeviceMemoryUsage usage = device.GetDeviceMemoryUsage();
            return $"pool reserved {usage.PoolReservedBytes >> 20} MiB, pool used {usage.PoolUsedBytes >> 20} MiB, "
                + $"driver free {usage.FreeBytes >> 20} MiB";
        }

        static double Decode(TextResult r) =>
            r.CompletionTokens > 1 && r.DecodeMilliseconds > 0 ? (r.CompletionTokens - 1) / (r.DecodeMilliseconds / 1000) : 0;
        static double Median(IReadOnlyList<double> values)
        {
            if (values.Count == 0) return 0;
            double[] sorted = [.. values.OrderBy(static v => v)];
            int mid = sorted.Length / 2;
            return sorted.Length % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
        }

        Func<Task<TextResult>> Text(string label) => () => Ask(load, tokens, report, failures,
            $"{label}, thinking off", [User("Write a numbered list of forty short facts about the sea, one per line.")], thinking: false);

        // Two warm-up turns, not timed: they fill the expert cache before the baseline.
        for (int w = 1; w <= 2; w++)
            await Ask(load, tokens, report, failures, $"warm-up {w} (untimed), thinking off",
                [User("Write a numbered list of forty short facts about the sea, one per line.")], thinking: false);

        // The warm baseline: three timed text turns before any image.
        List<double> baseline = [];
        for (int t = 1; t <= 3; t++)
        {
            TextResult? r = await Turn($"baseline text turn {t}", Text($"baseline text turn {t}"));
            if (r is not null) baseline.Add(Decode(r));
        }

        // One image: the tower reserves its room.
        TextResult? image = await Turn("one image", async () =>
        {
            DecodedPng png = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(imagePath));
            ImageData picture = new() { Rgb = png.Rgb, Width = png.Width, Height = png.Height };
            TextMessage question = new()
            {
                Role = TextRole.User, Content = "Describe this image in detail: its shapes, colours and layout. Write at least five sentences.",
                Images = [picture],
            };
            TextResult answer = await Ask(load, tokens, report, failures, "one image, thinking off", [question], thinking: false);
            if (expect is { Length: > 0 } && !answer.Text.Contains(expect, StringComparison.OrdinalIgnoreCase))
                failures.Add($"one image: the reply does not mention '{expect}'");
            return answer;
        });
        report.AppendLine($"one image decode: {(image is null ? 0 : Decode(image)):F2} tok/s");

        // The quiet period, then three timed text turns: the first one gives the reservation back before it generates.
        report.AppendLine($"quiet period of {idleSeconds} s begins");
        await Task.Delay(TimeSpan.FromSeconds(idleSeconds));
        List<double> afterRelease = [];
        for (int t = 1; t <= 3; t++)
        {
            TextResult? r = await Turn($"text turn {t} after the release", Text($"text turn {t} after the release"));
            if (r is not null) afterRelease.Add(Decode(r));
        }

        report.AppendLine($"median warm baseline text decode: {Median(baseline):F2} tok/s "
            + $"({string.Join(", ", baseline.Select(v => v.ToString("F2")))})");
        report.AppendLine($"median text decode after the release: {Median(afterRelease):F2} tok/s "
            + $"({string.Join(", ", afterRelease.Select(v => v.ToString("F2")))})");
        report.AppendLine(GpuMemory.Query());
        report.AppendLine(failures.Count == 0 ? "checks: all passed" : "checks failed: " + string.Join("; ", failures));
        output.WriteLine(report.ToString());
        if (ResolveOutput("QWEN4_WARM_OUT") is { } outPath) File.WriteAllText(outPath, report.ToString());

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>The loaded model's tokenizer against reference ids for the same texts: llama.cpp's <c>/tokenize</c> on the same GGUF, written by
    /// <c>llamacpp_reference.py --tokenize tokenizer_cases.json</c>. Every case must give the same ids, with control-token literals parsed or
    /// not as the case says; a case with <c>parse_special</c> false must also decode back to its text.</summary>
    [Qwen4RealWeightsFact(needsProbePrompt: false, requiredVariable: "QWEN4_TOKENIZE_REF")]
    public async Task Tokenizer_MatchesReferenceIds()
    {
        await loaded.EnsureLoadedAsync();
        string refPath = Environment.GetEnvironmentVariable("QWEN4_TOKENIZE_REF") is { Length: > 0 } r ? r
            : throw new InvalidOperationException("QWEN4_TOKENIZE_REF is unset.");
        string? outPath = ResolveOutput("QWEN4_TOKENIZE_OUT");
        JsonArray cases = JsonNode.Parse(File.ReadAllText(refPath))!["cases"]?.AsArray()
            ?? throw new InvalidOperationException($"{refPath} has no 'cases' array.");
        ILlmTokenizer tokenizer = loaded.Slot().SsmModel!.Tokenizer;
        List<string> differences = [];
        JsonArray results = [];
        int agreeing = 0;
        foreach (JsonNode? node in cases)
        {
            string text = node!["text"]!.GetValue<string>();
            bool special = node["parse_special"]?.GetValue<bool>() ?? true;
            int[] expected = [.. node["ids"]!.AsArray().Select(static n => n!.GetValue<int>())];
            int[] actual = tokenizer.Encode(text, addSpecial: special);
            string label = $"{JsonSerializer.Serialize(text.Length > 48 ? text[..48] + "…" : text)} (special {special.ToString().ToLowerInvariant()})";
            bool same = expected.AsSpan().SequenceEqual(actual);
            if (!same)
            {
                int at = 0;
                while (at < Math.Min(expected.Length, actual.Length) && expected[at] == actual[at]) at++;
                differences.Add($"{label}: first difference at {at} of {expected.Length}; reference [{Window(expected, at)}], engine [{Window(actual, at)}]");
            }
            // A case with parse_special true need not round-trip: Decode skips the control tokens its literals parse to.
            bool roundTrips = special || tokenizer.Decode(actual) == text;
            if (!roundTrips) differences.Add($"{label}: the engine's ids do not decode back to the text");
            if (same && roundTrips) agreeing++;
            results.Add(new JsonObject
            {
                ["text"] = text, ["parse_special"] = special, ["match"] = same, ["round_trip"] = roundTrips,
                ["reference_ids"] = new JsonArray([.. expected.Select(static i => (JsonNode?)i)]),
                ["engine_ids"] = new JsonArray([.. actual.Select(static i => (JsonNode?)i)]),
            });
        }
        string summary = $"Qwen4 tokenizer: {agreeing} of {cases.Count} cases agree with {Path.GetFileName(refPath)}";
        output.WriteLine(summary);
        foreach (string difference in differences) output.WriteLine("  " + difference);
        if (outPath is not null)
        {
            JsonObject report = new() { ["reference"] = refPath, ["summary"] = summary, ["cases"] = results };
            File.WriteAllText(outPath, report.ToJsonString(JsonOptions));
        }

        Assert.True(cases.Count > 0, $"{refPath} holds no cases");
        Assert.True(differences.Count == 0, $"{differences.Count} tokenizer difference(s):\n" + string.Join("\n", differences));
    }

    private static string Window(int[] ids, int at) => string.Join(", ", ids.Skip(Math.Max(0, at - 2)).Take(6));

    private async Task<TextResult> Ask(LoadInfo load, int maxTokens, StringBuilder report, List<string> failures, string label,
        IReadOnlyList<TextMessage> messages, bool thinking, string? system = null)
    {
        TextResult result = await loaded.Engine.Text.GenerateAsync(load.Spec, Request(load, maxTokens, messages, thinking, system));
        double decodeRate = result.CompletionTokens > 1 && result.DecodeMilliseconds > 0
            ? (result.CompletionTokens - 1) / (result.DecodeMilliseconds / 1000) : 0;
        report.AppendLine($"--- {label}: prompt {result.PromptTokens} tokens, prefill {result.PrefillMilliseconds:F0} ms; "
            + $"{result.CompletionTokens} tokens (stop {result.Stop}), {decodeRate:F2} tok/s after the first");
        if (result.Reasoning.Length > 0) report.AppendLine($"[reasoning] {result.Reasoning}");
        report.AppendLine(result.Text);
        if (result.CompletionTokens < 1 || result.CompletionTokens > maxTokens)
            failures.Add($"{label}: {result.CompletionTokens} completion tokens, outside 1..{maxTokens}");
        if (string.IsNullOrWhiteSpace(result.Text + result.Reasoning)) failures.Add($"{label}: the reply is empty");
        return result;
    }

    private static TextRequest Request(LoadInfo load, int maxTokens, IReadOnlyList<TextMessage> messages, bool thinking, string? system) => new()
    {
        Messages = messages,
        SystemPrompt = system,
        Device = load.Device,
        Placement = load.PlacementRequested,
        Temperature = 0,
        Greedy = true,
        MaxTokens = maxTokens,
        EnableThinking = thinking,
    };

    private static TextMessage User(string content) => new() { Role = TextRole.User, Content = content };

    /// <summary>The top <see cref="TopCount"/> ids by logit, with their logits and log-probabilities over the whole vocabulary.</summary>
    private static ProbeStep TopOf(int step, int seqLen, double ms, float[] logits)
    {
        double max = double.NegativeInfinity;
        foreach (float v in logits) max = Math.Max(max, v);
        double sum = 0;
        foreach (float v in logits) sum += Math.Exp(v - max);
        double logZ = max + Math.Log(sum);
        int[] ids = new int[TopCount];
        float[] top = new float[TopCount];
        Array.Fill(ids, -1);
        Array.Fill(top, float.NegativeInfinity);
        for (int i = 0; i < logits.Length; i++)
        {
            float v = logits[i];
            if (v <= top[TopCount - 1]) continue;
            int at = TopCount - 1;
            while (at > 0 && v > top[at - 1])
            {
                top[at] = top[at - 1];
                ids[at] = ids[at - 1];
                at--;
            }
            top[at] = v;
            ids[at] = i;
        }
        double[] logprobs = [.. top.Select(v => v - logZ)];
        return new ProbeStep(step, seqLen, ms, ids[0], ids, top, logprobs);
    }

    /// <summary>A follow-up that crosses the reserved context on real weights (run with <c>vram.textContextTokens</c> set, e.g. 32,768).
    /// Turn 1 is the first <c>QWEN4_GROWTH_FIRST</c> characters of <c>QWEN4_GROWTH_PROMPT_FILE</c> (about 30k tokens); turn 2 appends the
    /// reply and the next <c>QWEN4_GROWTH_MORE</c> characters, past the reserve. <c>QWEN4_GROWTH_MODE</c>:
    /// <list type="bullet">
    /// <item><c>grow</c> (default): turn 2 grows the caches and reuses turn 1; a third turn grows again.</item>
    /// <item><c>refuse</c>: the growth has no room (the trunk's test hook; with <c>QWEN4_GROWTH_REFUSE_DEVICE</c>, on that stage's device
    /// only), so turn 2 drops the conversation by name; turn 3 reuses turn 2.</item>
    /// <item><c>image</c>: turn 1 also carries <c>QWEN4_IMAGE</c>; turn 2, its follow-up past the reserve, prefills in full on the image
    /// generator (no reuse) and equals the full prefill.</item>
    /// <item><c>old-routes</c>: the profile is applied before the load; turn 2 prefills in full with no reuse note.</item>
    /// </list>
    /// Turn 1 replies with one token. Each reused turn's greedy reply is printed against the same turn prefilled in full under another
    /// tenant; a reused suffix of thousands of tokens runs in other passes than one full prefill, so a near-tie may tip (the growth itself is
    /// checked against a state sized from the start, Qwen4StateGrowthTests, and against a reserve that needs no growth). Every turn's prompt, cached
    /// tokens, time to first token, reuse note, decode rate, step-graph counts and each stage's free and pool-idle memory go to the output
    /// (and to <c>QWEN4_GROWTH_OUT</c>).</summary>
    [Qwen4RealWeightsFact(needsProbePrompt: false, requiredVariable: "QWEN4_GROWTH_PROMPT_FILE")]
    public async Task Chat_GrowthPastTheReserve()
    {
        string mode = Environment.GetEnvironmentVariable("QWEN4_GROWTH_MODE") is { Length: > 0 } m ? m : "grow";
        if (mode == "old-routes")
            HartsyInference.Core.Configuration.KnobStore.ApplyRunProfile(HartsyInference.Core.Configuration.KnobProfiles.OldRoutes);
        LoadInfo load = await loaded.EnsureLoadedAsync();
        string text = File.ReadAllText(Environment.GetEnvironmentVariable("QWEN4_GROWTH_PROMPT_FILE")!);
        int firstChars = ReadPositive("QWEN4_GROWTH_FIRST", 100_000), moreChars = ReadPositive("QWEN4_GROWTH_MORE", 20_000);
        TextDeviceSlot slot = loaded.Slot();
        Qwen4SsmModel model = (Qwen4SsmModel)slot.SsmModel!.Model;
        IBackend[] stages = StageBackends(slot);
        ITextService service = loaded.Engine.Text;
        List<string> lines = [$"mode {mode}, device {load.Device}, knobs {Environment.GetEnvironmentVariable("HARTSY_GPU_TEST_KNOBS")}"];
        List<string> failures = [];

        string Memory() => string.Join("; ", stages.Select(b =>
        {
            DeviceMemoryUsage u = b.GetDeviceMemoryUsage();
            return $"{b.Device}: free {u.FreeBytes >> 20} MiB, pool idle {u.PoolIdleBytes >> 20} MiB";
        }));
        async Task<TextResult> Turn(string name, TextRequest request)
        {
            string before = Memory();
            TextResult r = await service.GenerateAsync(load.Spec, request);
            StepGraphCounters g = model.Trunk.StepGraphStats;
            lines.Add($"{name}: prompt {r.PromptTokens}, cached {r.CachedPromptTokens}, ttft {r.PrefillMilliseconds:F0} ms, "
                + $"decode {r.Usage.DecodeTokensPerSecond:F1} tok/s, note {model.LastReuseNote ?? "none"}; graphs captures {g.Captures} "
                + $"recaptures {g.Recaptures} graph steps {g.GraphSteps} eager {g.EagerSteps} oom backoffs {g.OutOfMemoryBackoffs}");
            lines.Add($"  memory before: {before}");
            lines.Add($"  memory after:  {Memory()}");
            return r;
        }
        TextRequest Ask(List<TextMessage> messages) => new()
        {
            Messages = messages, Device = load.Device, Placement = load.PlacementRequested, Temperature = 0, Greedy = true, MaxTokens = 48,
            EnableThinking = false,
        };

        string opening = text[..Math.Min(firstChars, text.Length)];
        TextMessage firstMessage = new() { Role = TextRole.User, Content = opening + "\n\nWhat does this code do? Answer in two sentences." };
        if (mode == "image")
        {
            string imagePath = Environment.GetEnvironmentVariable("QWEN4_IMAGE") ?? throw new InvalidOperationException("QWEN4_IMAGE is unset.");
            DecodedPng png = PngDecoder.DecodeWithAlpha(File.ReadAllBytes(imagePath));
            firstMessage = firstMessage with
            {
                Images = [new ImageData { Rgb = png.Rgb, Width = png.Width, Height = png.Height }],
            };
        }
        List<TextMessage> history = [firstMessage];
        // A one-token turn 1 leaves a state built by prefill alone, so the reused turn 2 can equal the full prefill; a longer reply's state
        // is built by decode steps, whose summation order differs from a prefill's and can tip a long-context near-tie.
        TextResult one = await Turn("turn 1", Ask(history) with { MaxTokens = 1 });
        string? refuseOn = Environment.GetEnvironmentVariable("QWEN4_GROWTH_REFUSE_DEVICE") is { Length: > 0 } d ? d : null;
        if (mode == "refuse")
        {
            model.Trunk.GrowRoomForTest = 0;
            model.Trunk.GrowRoomForTestDevice = refuseOn;
        }
        string more = text[Math.Min(firstChars, text.Length)..Math.Min(firstChars + moreChars, text.Length)];
        List<TextMessage> second = [.. history, new TextMessage { Role = TextRole.Assistant, Content = one.Text },
            new TextMessage { Role = TextRole.User, Content = more + "\n\nAnd this part? One sentence." }];
        TextResult two = await Turn("turn 2", Ask(second));
        string? note = model.LastReuseNote;
        model.Trunk.GrowRoomForTest = null;
        model.Trunk.GrowRoomForTestDevice = null;
        TextResult full = await Turn("turn 2, full prefill (other tenant)", Ask(second) with { TenantId = "qwen4-growth-cold" });
        lines.Add($"turn 2 replies equal: {two.Text == full.Text}");
        if (two.Text != full.Text) lines.Add($"  reused: {two.Text}\n  full:   {full.Text}");
        switch (mode)
        {
            case "grow":
                if (two.CachedPromptTokens < one.PromptTokens - Qwen4SsmModel.MarkLead) failures.Add($"turn 2 reused {two.CachedPromptTokens}");
                if (note is null || !note.StartsWith("grew", StringComparison.Ordinal)) failures.Add($"turn 2's note: {note}");
                break;
            case "refuse":
                if (two.CachedPromptTokens != 0) failures.Add($"turn 2 reused {two.CachedPromptTokens} with no room");
                if (note is null || !note.Contains("growing the attention caches", StringComparison.Ordinal)) failures.Add($"turn 2's note: {note}");
                if (refuseOn is not null && note?.Contains($"on {refuseOn} ", StringComparison.Ordinal) != true)
                    failures.Add($"turn 2's refusal does not name {refuseOn}: {note}");
                break;
            case "image":
                // An image prompt runs on the image generator, which prefills in full and never offers the held state for reuse.
                if (two.CachedPromptTokens != 0) failures.Add($"the image follow-up reused {two.CachedPromptTokens}");
                if (note is not null && !note.Contains("image", StringComparison.Ordinal)) failures.Add($"turn 2's note: {note}");
                if (two.Text != full.Text) failures.Add("the image follow-up differs from the full prefill");
                break;
            case "old-routes":
                if (two.CachedPromptTokens != 0 || note is not null) failures.Add($"old-routes reused {two.CachedPromptTokens}, note {note}");
                break;
        }
        if (mode is "grow" or "refuse")
        {
            // A third turn on the conversation turn 2 left (grown, or rebuilt after the drop) reuses it, and a long one grows it again.
            string further = text[Math.Min(firstChars + moreChars, text.Length)..Math.Min(firstChars + 2 * moreChars, text.Length)];
            // The full turn 2 under the other tenant replaced the held conversation; turn 2 again under the default tenant rebuilds it, and
            // turn 3 carries that rebuilt turn's reply, the one the held state ends with.
            TextResult again = await Turn("turn 2 again (rebuilds the conversation)", Ask(second));
            List<TextMessage> third = [.. second, new TextMessage { Role = TextRole.Assistant, Content = again.Text },
                new TextMessage { Role = TextRole.User, Content = further + "\n\nAnd this? One sentence." }];
            TextResult three = await Turn("turn 3", Ask(third));
            if (three.CachedPromptTokens == 0) failures.Add("turn 3 reused nothing");
        }
        foreach (string line in lines) output.WriteLine(line);
        if (ResolveOutput("QWEN4_GROWTH_OUT") is { } outPath) File.WriteAllLines(outPath, lines);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>A long conversation's follow-up turn on real weights: turn 1 is <c>QWEN4_REUSE_PROMPT_FILE</c>'s text as the user message, turn 2
    /// appends the reply and a short question. Prints each turn's prompt and cached tokens and time to first token, then turn 2 again with the
    /// state dropped (a full re-prefill) and whether its greedy reply is the same. With <c>QWEN4_REUSE_OUT</c> the lines go to that file.</summary>
    [Qwen4RealWeightsFact(needsProbePrompt: false, requiredVariable: "QWEN4_REUSE_PROMPT_FILE")]
    public async Task Chat_FollowUpTurn_ReusesTheConversation()
    {
        LoadInfo load = await loaded.EnsureLoadedAsync();
        string text = File.ReadAllText(Environment.GetEnvironmentVariable("QWEN4_REUSE_PROMPT_FILE")!);
        ITextService service = loaded.Engine.Text;
        TextRequest first = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = text + "\n\nWhat does this code do? Answer in two sentences." }],
            Device = load.Device, Placement = load.PlacementRequested, Temperature = 0, Greedy = true, MaxTokens = 48, EnableThinking = false,
        };
        TextResult one = await service.GenerateAsync(load.Spec, first);
        TextRequest second = first with
        {
            Messages = [.. first.Messages, new TextMessage { Role = TextRole.Assistant, Content = one.Text },
                new TextMessage { Role = TextRole.User, Content = "Name the class it starts with." }],
        };
        TextResult two = await service.GenerateAsync(load.Spec, second);
        // A different tenant cannot start from the state: the same turn 2 re-prefills in full.
        TextResult full = await service.GenerateAsync(load.Spec, second with { TenantId = "qwen4-reuse-cold" });
        string[] lines =
        [
            $"turn 1: prompt {one.PromptTokens}, cached {one.CachedPromptTokens}, ttft {one.PrefillMilliseconds:F0} ms, decode " +
                $"{one.Usage.DecodeTokensPerSecond:F1} tok/s",
            $"turn 2 (reused): prompt {two.PromptTokens}, cached {two.CachedPromptTokens}, ttft {two.PrefillMilliseconds:F0} ms, decode " +
                $"{two.Usage.DecodeTokensPerSecond:F1} tok/s",
            $"turn 2 (full re-prefill): prompt {full.PromptTokens}, cached {full.CachedPromptTokens}, ttft {full.PrefillMilliseconds:F0} ms",
            $"turn 2 replies equal: {two.Text == full.Text}",
        ];
        foreach (string line in lines) output.WriteLine(line);
        if (ResolveOutput("QWEN4_REUSE_OUT") is { } outPath) File.WriteAllLines(outPath, lines);
        Assert.True(two.CachedPromptTokens >= one.PromptTokens - Qwen4SsmModel.MarkLead,
            $"turn 2 reused {two.CachedPromptTokens} of {one.PromptTokens}");
        Assert.Equal(0, full.CachedPromptTokens);
    }

    /// <summary>The same prompt twice in one conversation (a regenerated reply) on real weights: the second request goes back to the mark
    /// <see cref="Qwen4SsmModel.MarkLead"/> tokens before the prompt's end, prefills only those tokens and gives the first reply again, token
    /// for token (the same passes, so the same bits). Under the attention budget its steps replay the step graph the first request captured,
    /// which must read the state the roll-back restored. Past the 2,048-token selection budget every step runs eagerly and the graph is not
    /// tested, so the graph needs a prompt file under it (a few hundred tokens). Prints both replies' starts; with <c>QWEN4_REUSE_OUT</c> the
    /// lines go to that file.</summary>
    [Qwen4RealWeightsFact(needsProbePrompt: false, requiredVariable: "QWEN4_REUSE_PROMPT_FILE")]
    public async Task Chat_TheSamePromptAgain_GoesBackToItsMarkAndRepliesTheSame()
    {
        LoadInfo load = await loaded.EnsureLoadedAsync();
        string text = File.ReadAllText(Environment.GetEnvironmentVariable("QWEN4_REUSE_PROMPT_FILE")!);
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = text + "\n\nExplain in detail, step by step, what the code above does." }],
            Device = load.Device, Placement = load.PlacementRequested, Temperature = 0, Greedy = true, MaxTokens = 64, EnableThinking = false,
            TenantId = "qwen4-same-prompt",
        };
        TextResult one = await loaded.Engine.Text.GenerateAsync(load.Spec, request);
        TextResult two = await loaded.Engine.Text.GenerateAsync(load.Spec, request);
        string[] lines =
        [
            $"request 1: prompt {one.PromptTokens}, cached {one.CachedPromptTokens}, completion {one.CompletionTokens}: {Start(one.Text)}",
            $"request 2: prompt {two.PromptTokens}, cached {two.CachedPromptTokens}, completion {two.CompletionTokens}: {Start(two.Text)}",
            $"replies equal: {one.Text == two.Text}",
        ];
        foreach (string line in lines) output.WriteLine(line);
        if (ResolveOutput("QWEN4_REUSE_OUT") is { } outPath) File.AppendAllLines(outPath, lines);
        Assert.Equal(0, one.CachedPromptTokens);
        Assert.Equal(one.PromptTokens - Qwen4SsmModel.MarkLead, two.CachedPromptTokens);
        Assert.Equal(one.Text, two.Text);

        static string Start(string reply) => reply.Length <= 80 ? reply.ReplaceLineEndings(" ") : reply[..80].ReplaceLineEndings(" ") + "...";
    }

    private static IBackend[] StageBackends(TextDeviceSlot slot) =>
        slot.Placement is { } placement ? [.. placement.Stages.Select(static s => s.Backend)] : [slot.Backend!];

    private static void SampleUsed(IBackend[] backends, long[] peak)
    {
        for (int i = 0; i < backends.Length; i++)
        {
            DeviceMemoryUsage usage = backends[i].GetDeviceMemoryUsage();
            if (usage.TotalBytes > 0) peak[i] = Math.Max(peak[i], usage.TotalBytes - usage.FreeBytes);
        }
    }

    private static IReadOnlyList<OffloadReport> OffloadReports(TextDeviceSlot slot) =>
        [.. slot.ExpertOffloads.Select(static o =>
        {
            MoeOffloadStats s = o.Stats;
            return new OffloadReport(TextService.DescribeOffload(o), s.ResidentRows, s.StreamedRows, s.HostRows, s.Admitted, o.CacheBase.Stats.BudgetBytes);
        })];

    private static bool ReadDecodeMode()
    {
        string? raw = Environment.GetEnvironmentVariable("QWEN4_DECODE");
        if (string.IsNullOrWhiteSpace(raw) || raw.Equals("cached", StringComparison.OrdinalIgnoreCase)) return false;
        if (raw.Equals("recompute", StringComparison.OrdinalIgnoreCase)) return true;
        throw new InvalidOperationException($"QWEN4_DECODE must be cached or recompute, got '{raw}'.");
    }

    /// <summary>Applies <c>QWEN4_MAX_PASS_ROWS</c> to a trunk for the scope of one fact and restores the previous cap after it.</summary>
    private sealed class PassRowsScope : IDisposable
    {
        private readonly Qwen4Model _trunk;
        private readonly int _previous;

        public PassRowsScope(Qwen4Model trunk)
        {
            _trunk = trunk;
            _previous = trunk.MaxPassRows;
            _trunk.MaxPassRows = ReadPositive("QWEN4_MAX_PASS_ROWS", _previous);
        }

        public void Dispose() => _trunk.MaxPassRows = _previous;
    }

    private static int ReadPositive(string variable, int fallback, bool allowZero = false)
    {
        string? raw = Environment.GetEnvironmentVariable(variable);
        if (string.IsNullOrWhiteSpace(raw)) return fallback;
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) || n < (allowZero ? 0 : 1))
            throw new InvalidOperationException($"{variable} must be a {(allowZero ? "non-negative" : "positive")} integer, got '{raw}'.");
        return n;
    }

    /// <summary>The stage table with each stage's kernel launches, uploads, readbacks and stream waits when the driver counters ran.</summary>
    private static string StageTable()
    {
        Dictionary<string, (long, long, long, long)> counts = StageProfiler.CountSnapshot().ToDictionary(c => c.Label, c => (c.A, c.B, c.C, c.D));
        StringBuilder text = new("stage\tcalls\ttotal_ms\tlaunches\tuploads\treadbacks\twaits\n");
        foreach ((string label, long calls, double totalMs) in StageProfiler.Snapshot())
        {
            (long a, long b, long c, long d) = counts.GetValueOrDefault(label);
            text.Append(CultureInfo.InvariantCulture, $"{label}\t{calls}\t{totalMs:F2}\t{a}\t{b}\t{c}\t{d}\n");
        }
        return text.ToString();
    }

    /// <summary>An output path from <paramref name="variable"/>: absolute as given, relative under the repository root; null when unset.
    /// Its folder is created.</summary>
    private static string? ResolveOutput(string variable)
    {
        string? raw = Environment.GetEnvironmentVariable(variable);
        if (string.IsNullOrWhiteSpace(raw)) return null;
        string path = Path.IsPathRooted(raw) ? raw : Path.GetFullPath(Path.Combine(RepositoryRoot(), raw));
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        return path;
    }

    private static string RepositoryRoot()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, RepoMarker))) return dir.FullName;
        }
        throw new DirectoryNotFoundException($"No {RepoMarker} above the test assembly; give the output as an absolute path.");
    }

    /// <summary>The engine and the model it loaded, shared by the facts of the class. The load happens on the first fact that asks, so a run
    /// where every fact is skipped loads nothing.</summary>
    public sealed class LoadedModel : IDisposable
    {
        private readonly Lazy<Task<LoadInfo>> _load;
        private InferenceEngine? _engine;
        private string? _device;

        public LoadedModel() => _load = new Lazy<Task<LoadInfo>>(LoadAsync);

        /// <summary>The engine the model is loaded in; valid after <see cref="EnsureLoadedAsync"/>.</summary>
        public InferenceEngine Engine => _engine ?? throw new InvalidOperationException("The model is not loaded yet.");

        /// <summary>Loads the model once; later calls return the first load's record.</summary>
        public Task<LoadInfo> EnsureLoadedAsync() => _load.Value;

        /// <summary>The device slot holding the loaded model.</summary>
        internal TextDeviceSlot Slot() =>
            ((TextService)Engine.Text).SlotFor(_device) ?? throw new InvalidOperationException($"No slot holds a model on '{_device}'.");

        private async Task<LoadInfo> LoadAsync()
        {
            string path = Environment.GetEnvironmentVariable("QWEN4_GGUF_PATH")
                ?? throw new InvalidOperationException("QWEN4_GGUF_PATH is unset.");
            if (!File.Exists(path)) throw new FileNotFoundException("QWEN4_GGUF_PATH does not name an existing file.", path);
            string device = Environment.GetEnvironmentVariable("QWEN4_DEVICE") is { Length: > 0 } d ? d.Trim().ToLowerInvariant() : "cuda:0";
            string? placement = Environment.GetEnvironmentVariable("QWEN4_PLACEMENT") is { Length: > 0 } p ? p.Trim().ToLowerInvariant() : null;
            _device = device;
            IReadOnlyList<string> before = GpuMemory.Rows();
            _engine = new InferenceEngine(device);
            ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
            Stopwatch clock = Stopwatch.StartNew();
            // A one-token request loads the model the way a user's first request does, planner and offload included.
            await _engine.Text.GenerateAsync(spec, new TextRequest
            {
                Messages = [new TextMessage { Role = TextRole.User, Content = "Hi" }],
                Device = device,
                Placement = placement,
                Temperature = 0,
                Greedy = true,
                MaxTokens = 1,
                EnableThinking = false,
            });
            clock.Stop();
            TextDeviceSlot slot = Slot();
            if (slot.SsmModel?.Model is not Qwen4SsmModel)
                throw new InvalidOperationException($"'{Path.GetFileName(path)}' did not load as a qwen4exp trunk on {device}.");
            TextPlacement? planned = slot.PlannedPlacement;
            PlacementReport? placementReport = planned is null ? null
                : new PlacementReport(planned.Mode, planned.Devices, planned.ExpertBudgetBytes, planned.RequiredBytes, planned.AvailableBytes, planned.Reason);
            IReadOnlyList<StageReport> stages = slot.Placement is { } split
                ? [.. split.Stages.Select(static s => new StageReport(s.Backend.Capabilities.Name, s.StartLayer, s.EndLayer))]
                : [new StageReport(slot.Backend!.Capabilities.Name, 0, -1)];
            return new LoadInfo(path, device, placement, spec, clock.Elapsed.TotalMilliseconds, placementReport, stages, before, GpuMemory.Rows());
        }

        public void Dispose()
        {
            _engine?.Dispose();
            _engine = null;
        }
    }

    /// <summary>What the class load recorded. <c>LoadMs</c> includes the one-token request that triggered it. <c>Placement</c> is null when
    /// the load did not go through the planner: a composite device key, or a CPU device.</summary>
    public sealed record LoadInfo(string Path, string Device, string? PlacementRequested, ModelSpec Spec, double LoadMs, PlacementReport? Placement,
        IReadOnlyList<StageReport> Stages, IReadOnlyList<string> GpusBeforeLoad, IReadOnlyList<string> GpusAfterLoad);

    /// <summary>The planner's decision.</summary>
    public sealed record PlacementReport(TextPlacementMode Mode, IReadOnlyList<string> Devices, long ExpertBudgetBytes, long RequiredBytes,
        long AvailableBytes, string Reason);

    /// <summary>One stage of the loaded trunk. A single-device load has one stage with <c>EndLayer</c> -1 (every layer).</summary>
    public sealed record StageReport(string Backend, int StartLayer, int EndLayer);

    /// <summary>One expert offload's counters, cumulative from the load (the one-token load request included).</summary>
    public sealed record OffloadReport(string Description, long ResidentRows, long StreamedRows, long HostRows, long Admitted, long BudgetBytes);

    /// <summary>One step: the context length it saw, its time, its argmax, and the top-20 ids, logits and log-probabilities.</summary>
    public sealed record ProbeStep(int Step, int SeqLen, double Ms, int Token, int[] TopIds, float[] TopLogits, double[] TopLogprobs);

    /// <summary>The JSON record of one probe run. <c>DecodedIds</c> are the run's own argmaxes; <c>FedIds</c> what was appended (the same unless
    /// forced). Nothing in it is an absolute path.</summary>
    public sealed record ProbeRecord(string Checkpoint, string Architecture, string Device, string? PlacementRequested, PlacementReport? Placement,
        IReadOnlyList<StageReport> Stages, string Decode, string? ForcedFrom, string? Knobs, IReadOnlyList<string> GpusBeforeLoad,
        IReadOnlyList<string> GpusAfterLoad, double LoadMs, int PromptTokens, int NewTokens, double PrefillMs, double? MsPerToken,
        double? TokensPerSecond, string Note, int Vocab, string? LogitsFile, int[] PromptIds, int[] DecodedIds, int[] FedIds,
        IReadOnlyList<ProbeStep> Steps, double[] StagePeakUsedMib, IReadOnlyList<OffloadReport> Offload, string TimestampUtc);

    /// <summary>The probe's prompt, steps and optional teacher-forced continuation, read from the environment.</summary>
    private sealed record ProbeInput(int[] Prompt, IReadOnlyList<int>? Forced, string? ForcedFrom, int Tokens)
    {
        public static ProbeInput Read()
        {
            int tokens = ReadPositive("QWEN4_TOKENS", DefaultProbeTokens);
            string? forceFrom = Environment.GetEnvironmentVariable("QWEN4_FORCE_FROM");
            if (!string.IsNullOrWhiteSpace(forceFrom))
            {
                JsonNode root = JsonNode.Parse(File.ReadAllText(forceFrom)) ?? throw new InvalidDataException($"{forceFrom} is empty.");
                int[] prompt = IdsOf(root, "prompt_ids") ?? throw new InvalidDataException($"{forceFrom} has no prompt_ids.");
                int[] forced = IdsOf(root, "fed_ids") ?? IdsOf(root, "decoded_ids") ?? throw new InvalidDataException($"{forceFrom} has no fed_ids or decoded_ids.");
                if (RawIds() is { } own && !ParseIds(own).SequenceEqual(prompt))
                    throw new InvalidOperationException($"QWEN4_IDS differs from the prompt_ids of {forceFrom}; unset it to take the forced run's prompt.");
                if (forced.Length == 0) throw new InvalidDataException($"{forceFrom} forces no ids.");
                return new ProbeInput(prompt, forced, Path.GetFileName(forceFrom), tokens);
            }
            string raw = RawIds() ?? throw new InvalidOperationException("Set QWEN4_IDS, QWEN4_IDS_FILE or QWEN4_FORCE_FROM.");
            return new ProbeInput(ParseIds(raw), null, null, tokens);
        }

        public static string? RawIds()
        {
            string? inline = Environment.GetEnvironmentVariable("QWEN4_IDS");
            if (!string.IsNullOrWhiteSpace(inline)) return inline;
            string? file = Environment.GetEnvironmentVariable("QWEN4_IDS_FILE");
            return !string.IsNullOrWhiteSpace(file) ? File.ReadAllText(file) : null;
        }

        private static int[] ParseIds(string raw)
        {
            int[] ids = [.. raw.Split([',', ' ', '\t', '\r', '\n', '[', ']'], StringSplitOptions.RemoveEmptyEntries)
                .Select(static s => int.Parse(s, NumberStyles.Integer, CultureInfo.InvariantCulture))];
            if (ids.Length == 0) throw new InvalidOperationException("The prompt holds no token ids.");
            return ids;
        }

        private static int[]? IdsOf(JsonNode root, string key) =>
            root[key] is JsonArray array ? [.. array.Select(static n => n!.GetValue<int>())] : null;
    }

    /// <summary>Per-GPU used and total memory as nvidia-smi reports them, or the reason it could not be read.</summary>
    private static class GpuMemory
    {
        public static IReadOnlyList<string> Rows()
        {
            try
            {
                using Process smi = Process.Start(new ProcessStartInfo("nvidia-smi",
                    "--query-gpu=index,name,memory.used,memory.total --format=csv,noheader")
                {
                    RedirectStandardOutput = true,
                    UseShellExecute = false,
                })!;
                List<string> rows = [];
                while (smi.StandardOutput.ReadLine() is { } line)
                {
                    if (line.Length > 0) rows.Add(line.Trim());
                }
                smi.WaitForExit();
                return rows;
            }
            catch (System.ComponentModel.Win32Exception ex)
            {
                return [$"nvidia-smi not read ({ex.Message})"];
            }
        }

        public static string Query() => "nvidia-smi: " + string.Join(" | ", Rows());
    }
}

/// <summary>Skipped (never passed) unless QWEN4_GGUF_PATH names an existing file and, for the probe, a prompt is set, and for a fact that names
/// one, its input variable names an existing file. With <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> missing weights or a missing probe prompt fail the
/// fact instead; a fact's own input file still skips it, since a run that sets no image or reference did not ask for that fact. It does not check
/// for a CUDA device: on the default device, <c>cuda:0</c>, the load fails without one.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
internal sealed class Qwen4RealWeightsFactAttribute : FactAttribute
{
    public Qwen4RealWeightsFactAttribute(bool needsProbePrompt, string? requiredVariable = null)
    {
        string? input = requiredVariable is null ? null : Environment.GetEnvironmentVariable(requiredVariable);
        if (requiredVariable is not null && (string.IsNullOrWhiteSpace(input) || !File.Exists(input)))
        {
            Skip = $"SKIPPED: {requiredVariable} is unset or not an existing file; this fact did not run.";
            return;
        }
        if (Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1") return;
        string? path = Environment.GetEnvironmentVariable("QWEN4_GGUF_PATH");
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            Skip = "SKIPPED: QWEN4_GGUF_PATH is unset or not an existing file; the real-weight run did not run.";
        else if (needsProbePrompt && string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("QWEN4_FORCE_FROM"))
            && string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("QWEN4_IDS")) && string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("QWEN4_IDS_FILE")))
            Skip = "SKIPPED: set QWEN4_IDS, QWEN4_IDS_FILE or QWEN4_FORCE_FROM to run the probe; the real-weight probe did not run.";
    }
}
