using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Decision;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Replacement at an existing path must be visible to the next decision on a warm engine.</summary>
public sealed class DecisionCheckpointTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("decision-checkpoint-").FullName;
    private string PathOf(string file) => Path.Combine(_dir, file);
    private ModelSpec Spec => new() { Requested = "decision", Modality = Modality.Decision, LocalPath = _dir };

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public async Task RecalibrationMatchesFreshScoresEvenWithOriginalLengthAndTimestamp()
    {
        NemotronTinyRelease.Write(_dir);
        const string request = """{"state":"a short state","questions":{"q":{"type":"noul","instructions":"Is this urgent?"}}}""";
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        Func<string, IBackend, IDecisionPipeline> open = service.Opener;
        int loads = 0;
        service.Opener = (path, backend) =>
        {
            loads++;
            return open(path, backend);
        };

        string original = await service.DecideAsync(Spec, request);
        File.WriteAllText(PathOf("notes.txt"), "unrelated");
        File.WriteAllText(PathOf("model-other.safetensors"), "another export");
        File.WriteAllText(PathOf("tokenizer_config.json"), "{}");
        ModelSpec alias = Spec with { LocalPath = PathOf("model.safetensors") };
        Assert.Equal(original, await service.DecideAsync(alias, request));
        Assert.Equal(1, loads);

        string file = PathOf("decision.json");
        DateTime written = File.GetLastWriteTimeUtc(file);
        string changed = File.ReadAllText(file).Replace("\"noul\":1.0", "\"noul\":4.0", StringComparison.Ordinal);
        File.WriteAllText(file, changed);
        File.SetLastWriteTimeUtc(file, written);
        string actual = await service.DecideAsync(alias, request);
        Assert.NotEqual(original, actual);
        using InferenceEngine fresh = new("cpu");
        Assert.Equal(await fresh.Decisions.DecideAsync(Spec, request), actual);
        Assert.Equal(2, loads);

        File.Delete(file);
        await Assert.ThrowsAsync<FileNotFoundException>(() => service.DecideAsync(Spec, request));
        File.WriteAllText(file, changed);
        Assert.Equal(actual, await service.DecideAsync(Spec, request));
        Assert.Equal(4, loads);
    }

    [Theory]
    [InlineData("Nemotron", "model.safetensors")]
    [InlineData("Nemotron", "tokenizer.json")]
    [InlineData("Clef", "joint_head_config.json")]
    [InlineData("Clef", "joint_head.safetensors")]
    [InlineData("Clef", "model-00001-of-00002.safetensors")]
    [InlineData("Clef2", "tiktoken.model")]
    [InlineData("Clef2", "tokenizer_config.json")]
    [InlineData("Clef2", "custom.safetensors")]
    [InlineData("GGUF", "decision.gguf")]
    public async Task ReplacementWaitsForScoringAndRetiresOnlyItsRelease(string family, string component)
    {
        string config = family switch
        {
            "Nemotron" => """{"architectures":["NemotronForDecision"]}""",
            "Clef2" => """{"model_type":"qwen4_moe"}""",
            _ => "{}",
        };
        File.WriteAllText(PathOf("config.json"), config);
        File.WriteAllText(PathOf("model.safetensors.index.json"), """{"weight_map":{"w":"custom.safetensors"}}""");
        File.WriteAllText(PathOf(component), "original");
        ModelSpec spec = family == "GGUF" ? Spec with { LocalPath = PathOf(component) } : Spec;
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        Task<string>? queued = null;
        Probe first = new(() =>
        {
            Assert.Null(queued);
            File.AppendAllText(PathOf(component), "changed");
            queued = service.DecideAsync(spec, "{}");
            Assert.False(queued.IsCompleted);
        });
        Probe second = new();
        int loads = 0;
        service.Opener = (_, _) => ++loads == 1 ? first : second;
        await service.DecideAsync(spec, "{}");
        Assert.NotNull(queued);
        await queued.WaitAsync(TimeSpan.FromSeconds(15));
        Assert.Equal(1, first.Disposals);
        File.WriteAllText(PathOf("unused.safetensors"), "extra");
        Assert.Equal("ok", await service.DecideAsync(spec, "{}"));
        Assert.Equal(2, loads);
        Assert.Equal(2, second.Scores);
    }

    [SymbolicLinkFact]
    public async Task RepointedGgufWithSameLengthAndTimeInvalidatesTheLink()
    {
        string first = PathOf("a");
        string second = PathOf("b");
        File.WriteAllText(first, "a");
        File.WriteAllText(second, "b");
        File.SetLastWriteTimeUtc(second, File.GetLastWriteTimeUtc(first));
        string link = PathOf("decision.gguf");
        File.CreateSymbolicLink(link, first);
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        ModelSpec spec = Spec with { LocalPath = link };
        Probe original = new();
        Probe replacement = new();
        service.Opener = (_, _) => original;
        await service.DecideAsync(spec, "{}");
        File.Delete(link);
        File.CreateSymbolicLink(link, second);
        service.Opener = (_, _) => replacement;
        await service.DecideAsync(spec, "{}");
        Assert.Equal(1, original.Disposals);
        Assert.Equal(1, replacement.Scores);
    }

    [Fact]
    public async Task RemovedFileSelectorRetiresTheDirectoryEntryBeforeReopening()
    {
        File.WriteAllText(PathOf("config.json"), """{"architectures":["NemotronForDecision"]}""");
        string selector = PathOf("model.safetensors");
        File.WriteAllText(selector, "first");
        ModelSpec spec = Spec with { LocalPath = selector };
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        Probe original = new();
        Probe restored = new();
        int opens = 0;
        service.Opener = (_, _) => ++opens == 1 ? original : restored;
        await service.DecideAsync(spec, "{}");
        File.Delete(selector);
        await Assert.ThrowsAsync<FileNotFoundException>(() => service.DecideAsync(spec, "{}"));
        Assert.Equal(1, original.Disposals);
        Assert.Equal(1, opens);
        File.WriteAllText(selector, "first");
        await service.DecideAsync(Spec, "{}");
        Assert.Equal(1, restored.Scores);
    }

    [Fact]
    public async Task RemovedReleaseNeverFallsBackToItsParent()
    {
        NemotronTinyRelease.Write(_dir);
        string nested = Directory.CreateDirectory(PathOf("nested")).FullName;
        NemotronTinyRelease.Write(nested);
        ModelSpec spec = Spec with { LocalPath = nested };
        using InferenceEngine engine = new("cpu");
        const string request = """{"state":"s","questions":{"q":{"type":"noul","instructions":"i"}}}""";
        string answer = await engine.Decisions.DecideAsync(Spec, request);
        Assert.Equal(answer, await engine.Decisions.DecideAsync(spec, request));
        // Dispose the mapping first on Windows, which otherwise denies deletion of a mapped file.
        if (OperatingSystem.IsWindows()) engine.FreeMemory();
        Directory.Delete(nested, recursive: true);
        for (int attempt = 0; attempt < 2; attempt++)
            await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Decisions.DecideAsync(spec, request));
        Assert.Equal(answer, await engine.Decisions.DecideAsync(Spec, request));
    }

    [Fact]
    public async Task Clef2RebindingSameShardNamesWithOriginalMetadataForcesReload()
    {
        File.WriteAllText(PathOf("config.json"), """{"model_type":"qwen4_moe"}""");
        string index = PathOf("model.safetensors.index.json");
        string tokens = PathOf("tokenizer_config.json");
        File.WriteAllText(index, """{"weight_map":{"w1":"a.safetensors","w2":"b.safetensors"}}""");
        File.WriteAllText(tokens, """{"token":"a"}""");
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        int opens = 0;
        service.Opener = (_, _) =>
        {
            opens++;
            return new Probe();
        };
        await service.DecideAsync(Spec, "{}");
        DateTime stamp = File.GetLastWriteTimeUtc(index);
        File.WriteAllText(index, """{"weight_map":{"w1":"b.safetensors","w2":"a.safetensors"}}""");
        File.SetLastWriteTimeUtc(index, stamp);
        await service.DecideAsync(Spec, "{}");
        Assert.Equal(2, opens);
        stamp = File.GetLastWriteTimeUtc(tokens);
        File.WriteAllText(tokens, """{"token":"b"}""");
        File.SetLastWriteTimeUtc(tokens, stamp);
        await service.DecideAsync(Spec, "{}");
        Assert.Equal(3, opens);
    }

    [Fact]
    public async Task ShardSetChangeDuringLoadDisposesWithoutScoringOrPublishing()
    {
        using InferenceEngine engine = new("cpu");
        DecisionService service = (DecisionService)engine.Decisions;
        Probe first = new();
        Probe retry = new();
        service.Opener = (_, _) =>
        {
            File.WriteAllText(PathOf("model-new.safetensors"), "new");
            return first;
        };
        await Assert.ThrowsAsync<InvalidOperationException>(() => service.DecideAsync(Spec, "{}"));
        Assert.Equal(1, first.Disposals);
        Assert.Equal(0, first.Scores);
        service.Opener = (_, _) => retry;
        await service.DecideAsync(Spec, "{}");
        Assert.Equal(1, retry.Scores);
    }

    private sealed class Probe(Action? score = null) : IDecisionPipeline
    {
        internal int Scores { get; private set; }
        internal int Disposals { get; private set; }

        public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default)
        {
            score?.Invoke();
            Assert.Equal(0, Disposals);
            Scores++;
            return "ok";
        }

        public void Dispose() => Disposals++;
    }
}
