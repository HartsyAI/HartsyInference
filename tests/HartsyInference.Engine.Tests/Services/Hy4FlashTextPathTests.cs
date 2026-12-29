using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Tests;
using Xunit.Abstractions;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.Engine;
using HartsyInference.Engine.Diagnostics;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The Hy4 Flash Text path at the loader: a directory is probed as a Hugging Face checkpoint, recognised as a host reference family, and loaded as a
/// <see cref="Hy4FlashTextModel"/>; the refusals name the file or the size. The directory is a tiny synthetic checkpoint built from the reference dump.</summary>
[Collection(HostMemoryCountersCollection.Name)]
public sealed class Hy4FlashTextPathTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-hy4-text-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    private static string RepoDir
    {
        get
        {
            string? dir = AppContext.BaseDirectory;
            while (dir is not null && !Directory.Exists(Path.Combine(dir, "tests", "python-reference", "hy4_flash", "data"))) dir = Path.GetDirectoryName(dir);
            return dir ?? throw new DirectoryNotFoundException("tests/python-reference/hy4_flash/data not found.");
        }
    }

    private static string Hy4Dir(string name) => Path.Combine(RepoDir, "tests", "python-reference", "hy4_flash", name);

    // The loader needs config, weights, tokenizer and template; the tokenizer is the byte-level one the LLM tests build, with the template's own control tokens.
    private string Synthetic()
    {
        string dir = Path.Combine(_root, "hy4");
        Directory.CreateDirectory(dir);
        File.Copy(Hy4Dir("data/config.json"), Path.Combine(dir, "config.json"));
        File.Copy(Hy4Dir("data/weights.safetensors"), Path.Combine(dir, "model.safetensors"));
        File.Copy(Hy4Dir("chat_template.jinja"), Path.Combine(dir, "chat_template.jinja"));
        string template = File.ReadAllText(Hy4Dir("chat_template.jinja"));
        List<string> literals = [.. System.Text.RegularExpressions.Regex.Matches(template, @"'(<[^']*\{\}[^']*>)'")
            .Select(static m => m.Groups[1].Value.Replace("{}", ":opensource")).Distinct()];
        Dictionary<string, int> vocab = new(StringComparer.Ordinal);
        for (int c = 33; c <= 126; c++) vocab[((char)c).ToString()] = vocab.Count + 3;
        vocab["Ġ"] = vocab.Count + 3;
        vocab["Ċ"] = vocab.Count + 3;
        vocab["ĉ"] = vocab.Count + 3;
        vocab["zq"] = vocab.Count + 3;
        int next = vocab.Count + 3;
        List<object> added = [new { id = 1, content = "<｜hy_start:opensource｜>", special = true }, new { id = 2, content = "<｜hy_end:opensource｜>", special = true }];
        foreach (string literal in literals)
        {
            if (literal is "<｜hy_start:opensource｜>" or "<｜hy_end:opensource｜>") continue;
            // The image literals take the tiny config's image ids (250 to 252): the loader checks them against config.json.
            int id = literal switch
            {
                Hy4FlashChatTemplate.ImagePadLiteral => 250,
                Hy4FlashChatTemplate.ImageStartLiteral => 251,
                Hy4FlashChatTemplate.ImageEndLiteral => 252,
                _ => next++,
            };
            added.Add(new { id, content = literal, special = true });
        }
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), JsonSerializer.Serialize(new
        {
            version = "1.0",
            added_tokens = added,
            pre_tokenizer = new { type = "ByteLevel", add_prefix_space = false, trim_offsets = true, use_regex = true },
            post_processor = (object?)null,
            decoder = new { type = "ByteLevel" },
            model = new { type = "BPE", vocab, merges = new[] { "z q" }, ignore_merges = false },
        }));
        File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"), JsonSerializer.Serialize(new { bos_token = "<｜hy_start:opensource｜>", eos_token = "<｜hy_end:opensource｜>" }));
        File.WriteAllText(Path.Combine(dir, "generation_config.json"), "{\"eos_token_id\": 2}");
        return dir;
    }

    [Fact]
    public void Probe_RecognisesTheDirectoryAsAHostReferenceFamily_AndLoadsIt()
    {
        string dir = Synthetic();
        HfCheckpointInfo info = HfCheckpointDirectory.TryProbe(dir) ?? throw new InvalidOperationException("not probed as a Hugging Face checkpoint");
        Assert.Equal("hy_v4_flash", info.ModelType);
        Assert.True(HfTextDirectoryLoader.IsHy4Flash(info));
        Assert.True(HfTextDirectoryLoader.IsHostReferenceFamily(info));
        HfTextDirectoryLoader.RequireSupported(info);
        using CpuBackend backend = new();
        using IHostReferenceTextModel model = HfTextDirectoryLoader.LoadHostReference(info, backend);
        Assert.IsType<Hy4FlashTextModel>(model);
        Assert.Equal(1, model.Tokenizer.BosId);
    }

    [Fact]
    public void OpenReasoningCloseId_IsTheHy4CloseMarker_OnlyWhenThinkingIsOpen()
    {
        string dir = Synthetic();
        HfCheckpointInfo info = HfCheckpointDirectory.TryProbe(dir) ?? throw new InvalidOperationException("not probed as a Hugging Face checkpoint");
        using CpuBackend backend = new();
        using IHostReferenceTextModel model = HfTextDirectoryLoader.LoadHostReference(info, backend);
        Hy4FlashTextModel hy4 = Assert.IsType<Hy4FlashTextModel>(model);
        int close = hy4.Tokenizer.SpecialId(Hy4FlashChatTemplate.ReasoningMarkers[1]) ?? throw new InvalidOperationException("no close marker");
        List<TextMessage> messages = [new() { Role = TextRole.User, Content = "hello" }];
        GenerationRequest genRequest = new() { Messages = [new ChatMessage("user", "hello")] };
        TextRequest request = new() { Messages = messages };

        // The default prompt prefills the think block, so the close marker is the reasoning close.
        Assert.Equal(close, TextService.OpenReasoningCloseId(hy4.Template, hy4.Tokenizer, genRequest, request, rawCompletion: false));
        // Thinking switched off renders the empty pair: nothing is open, so no reasoning close.
        TextRequest thinkingOff = request with { EnableThinking = false };
        Assert.Null(TextService.OpenReasoningCloseId(hy4.Template, hy4.Tokenizer, genRequest, thinkingOff, rawCompletion: false));
        // A raw completion never splits.
        Assert.Null(TextService.OpenReasoningCloseId(hy4.Template, hy4.Tokenizer, genRequest, request, rawCompletion: true));
    }

    // The engine route end to end: the synthetic checkpoint is loaded as the request's model on the CPU and the image request runs through RunHy4Vision.
    [Fact]
    public async Task ImageRequest_RunsThroughTheEngineRoute_AndIsDeterministic()
    {
        string dir = Synthetic();
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        byte[] rgb = new byte[8 * 8 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)((i * 31) % 256);
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "What is this?", Images = [new ImageData { Rgb = rgb, Width = 8, Height = 8 }] }],
            Device = "cpu",
            Temperature = 0,
            MaxTokens = 3,
        };

        TextResult first = await engine.Text.GenerateAsync(spec, request);
        TextResult second = await engine.Text.GenerateAsync(spec, request);
        Assert.Equal(first.Text, second.Text);
        Assert.Equal(first.Reasoning, second.Reasoning);
    }

    // The route's split, on the Hy4 markers: the reasoning before the close is reasoning, the rest is the answer; a reply that never opened a block is all answer.
    [Fact]
    public void SplitVisionReasoning_SplitsOnTheHy4Markers()
    {
        string open = Hy4FlashChatTemplate.ReasoningMarkers[0], close = Hy4FlashChatTemplate.ReasoningMarkers[1];
        (string reasoning, string answer) = TextService.SplitVisionReasoning($"plan it{close}the answer", reasoningOpen: true, stoppedOnToken: true, open, close);
        Assert.Equal("plan it", reasoning);
        Assert.Equal("the answer", answer);

        (reasoning, answer) = TextService.SplitVisionReasoning($"{open}plan it{close}the answer", reasoningOpen: true, stoppedOnToken: true, open, close);
        Assert.Equal("plan it", reasoning);
        Assert.Equal("the answer", answer);

        // Out of budget inside the block: the text is reasoning and there is no answer yet.
        (reasoning, answer) = TextService.SplitVisionReasoning("still thinking", reasoningOpen: true, stoppedOnToken: false, open, close);
        Assert.Equal("still thinking", reasoning);
        Assert.Equal("", answer);

        // No block opened: the whole text is the answer.
        (reasoning, answer) = TextService.SplitVisionReasoning("plain answer", reasoningOpen: false, stoppedOnToken: true, open, close);
        Assert.Equal("", reasoning);
        Assert.Equal("plain answer", answer);
    }

    [Fact]
    public void FileWithAMalformedConfig_IsRefusedWithTheFieldName()
    {
        string dir = Synthetic();
        File.WriteAllText(Path.Combine(dir, "config.json"), File.ReadAllText(Path.Combine(dir, "config.json")).Replace("\"num_hidden_layers\": 3", "\"num_hidden_layers\": \"three\"", StringComparison.Ordinal));
        HfCheckpointInfo info = HfCheckpointDirectory.TryProbe(dir) ?? throw new InvalidOperationException("not probed");
        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => HfTextDirectoryLoader.RequireSupported(info));
        Assert.Contains("num_hidden_layers", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task StreamedBudget_IsCheckedBeforeEviction()
    {
        string dir = Synthetic();
        EngineOptions options = new() { Hy4FlashStreamingBudgetBytes = 1024 };
        await RefusalKeepsTheLoadedModel(dir, "Insufficient host memory", options, device: "cpu");
        Assert.Throws<OutOfHostMemoryException>(() => Hy4FlashHostPlanner.Plan(dir, 12L << 30, 1024));
    }

    [Fact]
    public async Task StreamingRejectsAnExplicitGpuBeforeEvictionOrMemoryChecks()
    {
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        TextRequest request = Prompt() with { Device = "vulkan:0" };
        using InferenceEngine engine = new("cpu", new EngineOptions { Hy4FlashStreamingBudgetBytes = 1024 });
        engine.HostMemoryProbe = () => throw new InvalidOperationException("Check the requested route first.");
        TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("vulkan:0");
        slot.Backend = new CpuBackend();
        slot.LoadedPath = "prior";
        NotSupportedException estimate = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.EstimateAsync(spec, new(1, 1) { Text = request }));
        NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request }));
        NotSupportedException load = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Text.GenerateAsync(spec, request));
        Assert.Contains("only on CPU", load.Message);
        Assert.Equal(preview.Message, estimate.Message);
        Assert.Equal(preview.Message, load.Message);
        Assert.Equal("prior", slot.LoadedPath);
        Assert.IsType<CpuBackend>(slot.Backend);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public async Task StreamedCpuRejectsConfiguredStagesBeforeOpeningWeights(int degree)
    {
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        TextRequest request = Prompt();
        PlacementConfig placement = new() { ShardDevices = ["cuda:0", "cuda:1"], TensorParallelDegree = degree };
        using InferenceEngine engine = new("cpu", new EngineOptions { Hy4FlashStreamingBudgetBytes = 8L << 30, Placement = placement });
        engine.HostMemoryProbe = () => throw new InvalidOperationException("Check the requested route first.");
        NotSupportedException estimate = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.EstimateAsync(spec, new(1, 1) { Text = request }));
        NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request }));
        NotSupportedException load = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Text.GenerateAsync(spec, request));
        Assert.Contains("split placement", load.Message);
        Assert.Equal(preview.Message, estimate.Message);
        Assert.Equal(preview.Message, load.Message);
    }

    [Fact]
    public async Task BoundedLayerStreaming_MatchesTheDefaultTextService()
    {
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
            Device = "cpu",
            Temperature = 0,
            MaxTokens = 4,
        };
        using InferenceEngine streamed = new("cpu", new EngineOptions { Hy4FlashStreamingBudgetBytes = 8L << 30 });
        streamed.HostMemoryProbe = () => new HostMemoryReading(8L << 30, 8L << 30, 8L << 30);
        using InferenceEngine resident = new("cpu");
        TextResult expected = await resident.Text.GenerateAsync(spec, request);
        TextResult actual = await streamed.Text.GenerateAsync(spec, request);
        TextDeviceSlot slot = ((TextService)streamed.Text).EnsureSlot("cpu");
        Assert.True(Assert.IsType<Hy4FlashTextModel>(slot.HostReference).Streaming);
        Assert.NotNull(slot.ResidencyPlan);
        Assert.Equal(MemoryFitVerdict.Streamed, slot.ResidencyPlan.Verdict);
        Assert.Contains("storage", slot.ResidencyPlan.Reason);
        Assert.Null(slot.Scheduler);
        Assert.Equal(expected.Text, actual.Text);
        Assert.Equal(expected.Reasoning, actual.Reasoning);
    }

    private sealed class Watch : IInferenceDiagnostics
    {
        internal List<(long Host, long Commit)> Active { get; } = [];
        internal Action? OnReady { get; set; }
        public void OnBackendReady(long requestId, IBackend backend) => OnReady?.Invoke();
        public void OnEvent(in InferenceDiagnosticEvent diagnostic)
        {
            if (diagnostic.Kind == InferenceDiagnosticKind.PrefillCompleted) Active.Add(MemoryReservation.PendingHost());
        }
    }

    private static TextRequest Prompt() => new()
    {
        Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
        Device = "cpu",
        Temperature = 0,
        MaxTokens = 2,
    };

    [Fact]
    public async Task CancellationAtThePipelineGatePrecedesImageScoreValidationAndHonorsUnload()
    {
        using IDisposable knobs = KnobProfile.Create("pipeline-cancel").With(EngineKnobs.ContinuousBatching, true).Push();
        using CancellationTokenSource cancel = new();
        using InferenceEngine engine = new("cpu");
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        TextRequest request = Prompt() with
        {
            Messages = [new TextMessage
            {
                Role = TextRole.User, Content = "Describe",
                Images = [new ImageData { Width = 8, Height = 8, Rgb = new byte[192] }],
            }],
            ReturnTokenScores = true,
            Memory = new MemoryPolicy { Retention = "unload" },
        };
        engine.PipelineGate = work =>
        {
            cancel.Cancel();
            work();
            return Task.CompletedTask;
        };

        OperationCanceledException error = await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            engine.Text.GenerateAsync(spec, request, cancel.Token));
        Assert.Equal(cancel.Token, error.CancellationToken);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Assert.Null(slot.LoadedPath);
        Assert.Null(slot.HostReference);
        Assert.Equal(1, slot.Lock.CurrentCount);
    }

    [Fact]
    public async Task CancellationAfterLoadHonorsUnloadWithoutReleasingAnUnrelatedSlot()
    {
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        TextRequest request = Prompt() with { Memory = new MemoryPolicy { Retention = "unload" } };
        Watch watch = new();
        using InferenceEngine engine = new("cpu", new EngineOptions { Hy4FlashStreamingBudgetBytes = 8L << 30, Diagnostics = watch });
        TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("cpu");
        slot.LoadedPath = "previous-model";
        slot.KeepUntilUnload = true;
        HostMemoryReading room = new(8L << 30, 8L << 30, 8L << 30);
        using CancellationTokenSource before = new();
        engine.HostMemoryProbe = () =>
        {
            before.Cancel();
            return room;
        };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Text.GenerateAsync(spec, request, before.Token));
        Assert.Equal("previous-model", slot.LoadedPath);
        Assert.True(slot.KeepUntilUnload);
        Assert.Equal(1, slot.Lock.CurrentCount);

        using CancellationTokenSource after = new();
        engine.HostMemoryProbe = () => room;
        watch.OnReady = after.Cancel;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Text.GenerateAsync(spec, request, after.Token));
        Assert.Empty(watch.Active);
        Assert.Null(slot.LoadedPath);
        Assert.Null(slot.HostReference);
        Assert.Null(slot.ResidencyPlan);
        Assert.False(slot.KeepUntilUnload);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        Assert.Equal(1, slot.Lock.CurrentCount);
    }

    [Fact]
    public async Task StreamedPreviewAdmitsTheLastPositionButNeverAnExtraOutput()
    {
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        using InferenceEngine engine = new("cpu", new EngineOptions { Hy4FlashStreamingBudgetBytes = 8L << 30 });
        engine.HostMemoryProbe = () => new HostMemoryReading(8L << 30, 8L << 30, 8L << 30);
        const int window = HfTextDirectoryLoader.MaxSequenceTokens;
        TextRequest exact = Prompt() with { Messages = [], RawTokenIds = [1], MaxTokens = window - 1 };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = exact });
        Assert.Equal(MemoryFitVerdict.Streamed, fit.Verdict);
        TextRequest extra = exact with { MaxTokens = window };
        NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = extra }));
        NotSupportedException load = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Text.GenerateAsync(spec, extra));
        Assert.Equal(preview.Message, load.Message);
        Assert.Contains("Shorten the request by 1", preview.Message);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Fact]
    public async Task StreamedColdAndWarmCallsReserveOnlyMissingCopiesAndRespectTheFullLimit()
    {
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        Hy4FlashStreamingProfile profile = Hy4FlashStreamingProfile.Inspect(dir, HfTextDirectoryLoader.MaxSequenceTokens);
        long cold = profile.WorkingSetBytes, warm = cold - profile.RetainedBytes;
        Assert.InRange(warm, 1, cold - 1);
        const long reserve = 5L << 30;
        Watch watch = new();
        using InferenceEngine engine = new("cpu", new EngineOptions
        {
            Hy4FlashStreamingBudgetBytes = 8L << 30, Diagnostics = watch,
            Memory = new MemoryPolicy { RamReserve = "5GiB" },
        });
        TextRequest request = Prompt() with
        {
            Memory = new MemoryPolicy { RamLimit = FormattableString.Invariant($"{cold + reserve}"), RamReserve = "1GiB" },
        };
        MemoryEstimateRequest work = new(1, 1) { Text = request };
        long room = cold;
        engine.HostMemoryProbe = () => new HostMemoryReading(8L << 30, reserve + room, room);
        MemoryFit initial = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Streamed, initial.Verdict);
        Assert.Equal(cold, initial.Host!.Load!.RequiredBytes);
        Assert.False(initial.Host.Load.Cached);
        Assert.Equal(reserve, initial.Host.Load.ReserveBytes);
        Assert.Equal(cold, (await engine.MemoryEstimation.EstimateAsync(spec, work)).PeakResidentBytes);
        watch.OnReady = () => room = warm;
        TextResult first = await engine.Text.GenerateAsync(spec, request);
        Assert.Equal((warm, warm), Assert.Single(watch.Active));
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        MemoryFit reused = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Streamed, reused.Verdict);
        Assert.True(reused.Host!.Load!.Cached);
        Assert.Equal(warm, reused.Host.Load.CommitBytes);
        Assert.Equal(warm, reused.Host.Load.RequiredBytes);
        Assert.Equal(cold, reused.Host.Estimate.OwnedBytes);
        TextResult second = await engine.Text.GenerateAsync(spec, request);
        Assert.Equal(first.Text, second.Text);
        Assert.Equal(2, watch.Active.Count);
        Assert.Equal((warm, warm), watch.Active[1]);

        TextRequest tighter = request with { Memory = new MemoryPolicy { RamLimit = FormattableString.Invariant($"{cold + reserve - 1}") } };
        MemoryFit capped = await engine.MemoryEstimation.AssessAsync(spec, work with { Text = tighter });
        Assert.Equal(MemoryFitVerdict.Infeasible, capped.Verdict);
        Assert.Contains("configured limit", capped.Reason);
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Text.GenerateAsync(spec, tighter));
        // The slot passed its warm check, then another process consumed one byte before the execution gate.
        watch.OnReady = () => room = warm - 1;
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Text.GenerateAsync(spec, request));
        Assert.Equal(2, watch.Active.Count);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
    }

    [Theory]
    [InlineData("host")]
    [InlineData("commit")]
    public async Task CompetingReservationRefusesBeforeReplacement(string resource)
    {
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        long cold = Hy4FlashStreamingProfile.Inspect(dir, HfTextDirectoryLoader.MaxSequenceTokens).WorkingSetBytes;
        using InferenceEngine engine = new("cpu", new EngineOptions { Hy4FlashStreamingBudgetBytes = 8L << 30 });
        engine.HostMemoryProbe = () => new HostMemoryReading(8L << 30, cold + (4L << 30), cold);
        TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("cpu");
        slot.LoadedPath = "prior";
        TextRequest request = Prompt();
        using (MemoryReservation other = MemoryReservation.Acquire([new MemoryClaim(resource, 1, cold)]))
        {
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request });
            Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
            Assert.Contains(resource, fit.Reason);
            Assert.True(fit.Host!.Load!.BlockedByReservation);
            Assert.Equal(1, resource == "host" ? fit.Host!.Load!.PendingBytes : fit.Host!.Load!.PendingCommitBytes);
            OutOfHostMemoryException failure = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Text.GenerateAsync(spec, request));
            Assert.True(failure.BlockedByReservation);
            Assert.Equal(resource == "host" ? cold + (4L << 30) : cold, failure.RequiredBytes);
            Assert.Equal(failure.RequiredBytes - 1, failure.AvailableBytes);
            Assert.Contains(fit.Reason, failure.Message);
            List<TextChunk> chunks = [];
            await foreach (TextChunk chunk in engine.Text.StreamAsync(spec, request)) chunks.Add(chunk);
            OutOfHostMemoryException streamed = Assert.IsType<OutOfHostMemoryException>(Assert.Single(chunks).Fault);
            Assert.True(streamed.BlockedByReservation);
            Assert.Equal(failure.Message, streamed.Message);
            Assert.Equal("prior", slot.LoadedPath);
        }
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        engine.HostMemoryProbe = () => new HostMemoryReading(null, null, cold);
        Assert.Equal(MemoryFitVerdict.Unknown, (await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request })).Verdict);
        await Assert.ThrowsAsync<NotSupportedException>(() => engine.Text.GenerateAsync(spec, request));
        Assert.Equal("prior", slot.LoadedPath);
    }

    [Theory]
    [InlineData(true, "oversized", "16384")]
    [InlineData(true, "rendered", "16384")]
    [InlineData(true, "prefix", "prefix capacity")]
    [InlineData(true, "video", "Video input")]
    [InlineData(true, "image", "text input only")]
    [InlineData(true, "storage", "storage reads")]
    [InlineData(false, "limit", "no profile")]
    public async Task UnsupportedInputOrPolicyLeavesPriorSlotInPlace(bool streaming, string scenario, string reason)
    {
        string dir = Synthetic();
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        using InferenceEngine engine = new("cpu", new EngineOptions { Hy4FlashStreamingBudgetBytes = streaming ? 8L << 30 : null });
        engine.HostMemoryProbe = () => throw new InvalidOperationException("Should refuse before host admission.");
        TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("cpu");
        slot.LoadedPath = "prior";
        TextRequest request = scenario switch
        {
            "oversized" => Prompt() with { Messages = [], RawTokenIds = [1], MaxTokens = int.MaxValue, ReturnTokenScores = true },
            "rendered" => Prompt() with { MaxTokens = HfTextDirectoryLoader.MaxSequenceTokens - 2 },
            "prefix" => Prompt() with { PrefixCacheCapacityHint = HfTextDirectoryLoader.MaxSequenceTokens + 1 },
            "video" => Prompt() with
            {
                Messages = [new TextMessage
                {
                    Role = TextRole.User, Content = "Describe",
                    VideoFrames = [new TimedImage { Image = new ImageData { Width = 8, Height = 8, Rgb = new byte[192] }, TimestampSeconds = 0 }],
                }],
            },
            "image" => Prompt() with
            {
                Messages = [new TextMessage { Role = TextRole.User, Content = "Describe", Images = [new ImageData { Width = 8, Height = 8, Rgb = new byte[192] }] }],
            },
            "storage" => Prompt() with { Memory = new MemoryPolicy { StorageOffload = "off" } },
            _ => Prompt() with { Memory = new MemoryPolicy { RamLimit = "8GiB" } },
        };
        NotSupportedException preview = await Assert.ThrowsAsync<NotSupportedException>(() =>
            engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request }));
        Assert.Contains(reason, preview.Message);
        NotSupportedException load = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Text.GenerateAsync(spec, request));
        Assert.Equal(preview.Message, load.Message);
        Assert.Equal("prior", slot.LoadedPath);
    }

    [Fact]
    public void StreamedSequenceBoundAllowsTheFinalPositionAndUsesTheForcedOutputCount()
    {
        const int limit = HfTextDirectoryLoader.MaxSequenceTokens;
        TextRequest request = Prompt() with
        {
            RawTokenIds = [1], Messages = [], PrefixCacheCapacityHint = limit, MaxTokens = limit - 1,
        };
        Hy4FlashHostPlanner.Context.Validate(new MemoryPolicy(), request);
        Assert.Throws<NotSupportedException>(() => Hy4FlashHostPlanner.Context.Validate(new MemoryPolicy(), request with { MaxTokens = limit }));
        Hy4FlashHostPlanner.Context.Validate(new MemoryPolicy(), request with { ForcedTokenIds = [1, 2], MaxTokens = int.MaxValue });
    }

    [Fact]
    public async Task RawTokenStreaming_ReportsFiniteScoresForGreedyDecode()
    {
        await GreedyDecode(Synthetic(), [1], synthetic: true);
    }

    [Fact]
    public async Task IncompleteConsolidatedPayload_IsRefusedBeforeEviction()
    {
        string dir = Synthetic();
        using (FileStream file = File.Open(Path.Combine(dir, "model.safetensors"), FileMode.Append)) file.WriteByte(0);
        await RefusalKeepsTheLoadedModel(dir, "payload");
        await RefusalKeepsTheLoadedModel(dir, "payload", new EngineOptions { Hy4FlashStreamingBudgetBytes = 8L << 30 }, device: "cpu");
    }

    [RealWeightsFact("HARTSY_HY41_INT4_SINGLE")]
    [Trait("Category", "Integration")]
    public async Task ReleasedSingleInt4_StreamsShortCompletion()
    {
        string file = Path.GetFullPath(Environment.GetEnvironmentVariable("HARTSY_HY41_INT4_SINGLE")!);
        string dir = Path.GetDirectoryName(file)!;
        Assert.Equal(file, Assert.Single(Directory.GetFiles(dir, "*.safetensors")));
        Assert.False(File.Exists(Path.Combine(dir, HfCheckpointDirectory.IndexFileName)));
        Assert.True(Hy4FlashConfig.Load(Path.Combine(dir, "config.json")).IsMixedInt4);
        await GreedyDecode(dir, [802, 5466, 19405]);
    }

    [RealWeightsFact("HARTSY_HY41_INT4_INDEX")]
    [Trait("Category", "Integration")]
    public async Task ReleasedInt4_StreamsTwoGreedyTokensFromBos()
    {
        await GreedyDecode(ReleasedDirectory(), [120000]);
    }

    [RealWeightsFact("HARTSY_HY41_INT4_INDEX")]
    [Trait("Category", "Integration")]
    public async Task ReleasedInt4_StreamsShortCompletion()
    {
        // "The quick brown" encoded by the released tokenizer with no chat template.
        await GreedyDecode(ReleasedDirectory(), [802, 5466, 19405]);
    }

    private static string ReleasedDirectory()
    {
        string index = Environment.GetEnvironmentVariable("HARTSY_HY41_INT4_INDEX")!;
        return Path.GetDirectoryName(Path.GetFullPath(index))!;
    }

    private async Task GreedyDecode(string directory, int[] prompt, bool synthetic = false)
    {
        ModelSpec spec = new() { Requested = directory, Modality = Modality.Text, LocalPath = directory };
        TextRequest request = new()
        {
            Messages = [],
            RawTokenIds = prompt,
            Device = "cpu",
            Temperature = 0,
            MaxTokens = 2,
            ReturnTokenScores = true,
        };
        using InferenceEngine engine = new("cpu", new EngineOptions { Hy4FlashStreamingBudgetBytes = 12L << 30 });
        if (synthetic) engine.HostMemoryProbe = () => new HostMemoryReading(8L << 30, 8L << 30, 8L << 30);
        Stopwatch timer = Stopwatch.StartNew();
        TextResult result = await engine.Text.GenerateAsync(spec, request);
        timer.Stop();
        using Process process = Process.GetCurrentProcess();
        output.WriteLine($"Wall {timer.Elapsed.TotalSeconds:F3}s, prefill {result.PrefillMilliseconds:F2} ms, decode {result.DecodeMilliseconds:F2} ms");
        output.WriteLine($"Test host peak working set {process.PeakWorkingSet64} bytes, output {JsonSerializer.Serialize(result.Text)}");
        Assert.Equal(prompt.Length, result.PromptTokens);
        Assert.NotNull(result.TokenScores);
        output.WriteLine($"Token scores {JsonSerializer.Serialize(result.TokenScores)}");
        Assert.Equal(2, result.TokenScores.Count);
        Assert.All(result.TokenScores, static score =>
        {
            Assert.True(float.IsFinite(score.LogProb));
            Assert.Equal(score.TopTokenId, score.TokenId);
        });
    }

    // A sparse-looking weights file just over the host limit: the size is what is refused, so its contents need not be a model.
    private string Oversize()
    {
        string dir = Path.Combine(_root, "oversize");
        Directory.CreateDirectory(dir);
        File.Copy(Hy4Dir("data/config.json"), Path.Combine(dir, "config.json"));
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), "{}");
        const int floats = (1 << 28) + (1 << 18);
        byte[] header = JsonSerializer.SerializeToUtf8Bytes(new
        {
            weights = new { dtype = "F32", shape = new[] { floats }, data_offsets = new[] { 0, floats * sizeof(float) } },
        });
        using (FileStream stream = File.Create(Path.Combine(dir, "weights.safetensors")))
        {
            stream.Write(BitConverter.GetBytes((long)header.Length));
            stream.Write(header);
            stream.SetLength(stream.Position + floats * sizeof(float));
        }
        return dir;
    }

    // The loaded model must survive a refused load: the slot keeps its backend and the path it was loaded from.
    private async Task RefusalKeepsTheLoadedModel(string dir, string expected, EngineOptions? options = null, string device = "vulkan:0")
    {
        ModelSpec spec = new() { Requested = dir, Modality = Modality.Text, LocalPath = dir };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
            Device = device,
            Temperature = 0,
            MaxTokens = 1,
        };
        using InferenceEngine engine = new("cpu", options);
        TextService text = (TextService)engine.Text;
        TextDeviceSlot slot = text.EnsureSlot(device);
        CpuBackend previous = new();
        slot.Backend = previous;
        slot.LoadedPath = "previous-model-directory";

        HartsyInferenceException error = await Assert.ThrowsAnyAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, request));

        Assert.Contains(expected, error.Message, StringComparison.Ordinal);
        Assert.Same(previous, slot.Backend);
        Assert.Equal("previous-model-directory", slot.LoadedPath);
    }

    [Fact]
    public async Task OversizeHy4_IsRefusedBeforeTheLoadedModelIsUnloaded()
    {
        await RefusalKeepsTheLoadedModel(Oversize(), "MiB of weights");
    }

    [Fact]
    public async Task Hy4WithoutTokenizer_IsRefusedBeforeTheLoadedModelIsUnloaded()
    {
        string dir = Synthetic();
        File.Delete(Path.Combine(dir, "tokenizer.json"));
        await RefusalKeepsTheLoadedModel(dir, "tokenizer.json");
    }
}
