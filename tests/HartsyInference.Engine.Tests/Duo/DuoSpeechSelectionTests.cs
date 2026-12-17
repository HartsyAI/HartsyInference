using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>How a Duo conversation's recogniser is chosen: a Whisper id resolves only to its folder under the models root and is refused, naming
/// that folder relative to the root, when the files are missing; a Whisper folder and a Qwen3-ASR speech folder are checked for their files; an
/// unknown engine or reference is refused with one message by the resolver and by the conversation service; and the service opens the selection
/// it resolved, for both engines. No message names an absolute path.</summary>
// The models root is process-global: this class shares the "ModelsRootKnob" collection with every other test that sets it.
[Collection("ModelsRootKnob")]
public sealed class DuoSpeechSelectionTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"duo-speech-{Guid.NewGuid():N}");

    public DuoSpeechSelectionTests()
    {
        Directory.CreateDirectory(_root);
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        try
        {
            Directory.Delete(_root, recursive: true);
        }
        catch (IOException)
        {
            // A loaded checkpoint's weights stay mapped until the process collects them; the temp folder outlives the test then.
        }
    }

    [Theory]
    [InlineData("whisper:base", "openai/whisper-base")]
    [InlineData("whisper", "openai/whisper-base")]
    [InlineData("Whisper:small.en", "openai/whisper-small.en")]
    [InlineData("whisper:large-v3-turbo", "openai/whisper-large-v3-turbo")]
    [InlineData("distilwhisper:large-v3", "distil-whisper/distil-large-v3")]
    public void AWhisperId_ResolvesToItsFolderUnderTheModelsRoot(string id, string repo)
    {
        string folder = WhisperFolder(Path.Combine(_root, "audio", "stt", repo.Replace("/", "--", StringComparison.Ordinal)));

        DuoSpeechSelection selection = DuoSpeechSelection.Resolve(null, id);

        Assert.Equal(DuoSpeechSelection.Whisper, selection.Engine);
        Assert.Equal(repo, selection.WhisperRepo);
        Assert.Equal(Path.GetFullPath(folder), Path.GetFullPath(selection.Folder));
    }

    [Fact]
    public void AWhisperIdNotOnDisk_IsRefusedNamingTheExpectedFolder_AndCreatesNothing()
    {
        FileNotFoundException refused = Assert.Throws<FileNotFoundException>(() => DuoSpeechSelection.Resolve("whisper", "whisper:base"));

        Assert.Equal("Whisper model 'whisper:base' is not on disk: vocab.json, merges.txt, config.json, model.safetensors expected in "
            + "audio/stt/openai--whisper-base under the models root. Nothing is downloaded; place the files there, or give the model's folder.",
            refused.Message);
        Assert.False(Directory.Exists(Path.Combine(_root, "audio")));
    }

    [Fact]
    public void AWhisperFolder_IsCheckedForItsFiles_AndASpeechFolderGetsAHint()
    {
        string folder = WhisperFolder(Path.Combine(_root, "my-whisper"));
        Assert.Null(DuoSpeechSelection.Refusal(null, folder));
        Assert.Null(DuoSpeechSelection.Resolve(null, folder).WhisperRepo);

        File.Delete(Path.Combine(folder, "model.safetensors"));
        File.Delete(Path.Combine(folder, "merges.txt"));
        Assert.Equal("The Whisper model folder has no merges.txt, model.safetensors.", DuoSpeechSelection.Refusal(null, folder));

        string speech = SpeechFolder();
        string? hint = DuoSpeechSelection.Refusal(null, speech);
        Assert.Contains("set the speech engine to qwen3-asr", hint, StringComparison.Ordinal);
        Assert.DoesNotContain(_root, hint, StringComparison.Ordinal);
    }

    [Fact]
    public void AQwen3AsrSpeechFolder_Resolves_AndAMissingAlignerOrANonFolderIsRefused()
    {
        string speech = SpeechFolder();
        DuoSpeechSelection selection = DuoSpeechSelection.Resolve("Qwen3-ASR", speech);
        Assert.Equal(DuoSpeechSelection.Qwen3Asr, selection.Engine);
        Assert.Equal(speech, selection.Folder);
        Assert.Equal((Path.Combine(speech, "recognizer"), Path.Combine(speech, "forced-aligner")),
            Qwen3AsrDuoUserSpeechTranscriber.SpeechFolders(selection.Folder));

        Assert.StartsWith("The qwen3-asr speech model must be an existing folder", DuoSpeechSelection.Refusal("qwen3-asr", "whisper:base"),
            StringComparison.Ordinal);
        File.Delete(Path.Combine(speech, "forced-aligner", "config.json"));
        string? missing = DuoSpeechSelection.Refusal("qwen3-asr", speech);
        Assert.StartsWith("The speech folder has no forced-aligner/config.json", missing, StringComparison.Ordinal);
        Assert.DoesNotContain(_root, missing, StringComparison.Ordinal);
    }

    /// <summary>Every file the loaders read is checked, so a folder missing its shards or its tokenizer is a refusal naming the file relative to the
    /// folder, not a loader error naming a server path.</summary>
    [Theory]
    [InlineData("recognizer", "model.safetensors", "The speech folder has no recognizer/*.safetensors")]
    [InlineData("forced-aligner", "model-00001-of-00001.safetensors", "The speech folder has no forced-aligner/*.safetensors")]
    [InlineData("recognizer", "vocab.json", "The speech folder has no recognizer/vocab.json")]
    [InlineData("recognizer", "tokenizer_config.json", "The speech folder has no recognizer/tokenizer_config.json")]
    [InlineData("forced-aligner", "tokenizer_config.json", "The speech folder has no forced-aligner/tokenizer_config.json")]
    public void ASpeechFolderMissingAFileTheLoaderReads_IsRefusedByName(string part, string file, string expected)
    {
        string speech = SpeechFolder();
        File.Delete(Path.Combine(speech, part, file));
        FileNotFoundException refused = Assert.Throws<FileNotFoundException>(() => DuoSpeechSelection.Resolve("qwen3-asr", speech));
        Assert.StartsWith(expected, refused.Message, StringComparison.Ordinal);
        Assert.DoesNotContain(_root, refused.Message, StringComparison.Ordinal);
    }

    /// <summary>The configs' model types tell the engines apart: Qwen3-ASR's checkpoint is no Whisper folder even with Whisper's file names, one of
    /// its two checkpoints is no speech folder, and each refusal names the engine or folder to use.</summary>
    [Fact]
    public void ModelTypes_KeepEachEngineToItsOwnFolders()
    {
        string speech = SpeechFolder();
        string recognizer = Path.Combine(speech, "recognizer");

        string? asWhisper = DuoSpeechSelection.Refusal(null, recognizer);
        Assert.StartsWith("The folder holds Qwen3-ASR, not Whisper: it is the release's recognizer/. Set the speech engine to qwen3-asr and give its "
            + "parent, the speech folder.", asWhisper, StringComparison.Ordinal);
        Assert.StartsWith("The folder holds Qwen3-ASR, not Whisper: it holds recognizer/.", DuoSpeechSelection.Refusal(null, speech),
            StringComparison.Ordinal);
        Assert.StartsWith("The folder is the release's forced-aligner/ itself; give its parent", DuoSpeechSelection.Refusal("qwen3-asr",
            Path.Combine(speech, "forced-aligner")), StringComparison.Ordinal);

        string whisper = WhisperFolder(Path.Combine(_root, "not-whisper"));
        File.WriteAllText(Path.Combine(whisper, "config.json"), """{"model_type":"wav2vec2"}""");
        Assert.Equal("the folder's config.json is wav2vec2, not whisper.", DuoSpeechSelection.Refusal(null, whisper));

        File.WriteAllText(Path.Combine(speech, "forced-aligner", "config.json"), """{"model_type":"qwen3_asr","thinker_config":{"model_type":"qwen3_asr"}}""");
        Assert.Equal("forced-aligner/config.json is qwen3_asr (qwen3_asr), not qwen3_asr (qwen3_forced_aligner).",
            DuoSpeechSelection.Refusal("qwen3-asr", speech));
    }

    /// <summary>A Whisper id names a known size or a repo; an unknown size is refused rather than read as the family's default.</summary>
    [Theory]
    [InlineData("whisper:junk", "Speech model 'whisper:junk' names no whisper size; use one of tiny, tiny.en, base")]
    [InlineData("distilwhisper:base", "Speech model 'distilwhisper:base' names no distilwhisper size; use one of large-v2")]
    public void AnUnknownWhisperSize_IsRefused(string reference, string expected) =>
        Assert.StartsWith(expected, DuoSpeechSelection.Refusal(null, reference), StringComparison.Ordinal);

    /// <summary>The tiny random Whisper loads from its folder with the geometry its config.json gives (no release's name), opens as a Duo conversation
    /// selects it, places its weights and decodes a chunk of speech-loud noise; files that are there but do not load are refused without a path.</summary>
    [Fact]
    public async Task ATinyWhisperFolder_LoadsFromItsConfig_OpensAndDecodes_AndAFolderThatDoesNotLoadIsRefusedWithoutAPath()
    {
        string folder = DuoSpeechFolders.TinyWhisper(Path.Combine(_root, "tiny-whisper"));
        using (WhisperPipeline pipeline = WhisperPipeline.LoadFromDirectory(folder))
        {
            Assert.True(pipeline.IsMultilingual);
            Assert.Equal("tiny-whisper", pipeline.ModelName);
            Assert.NotEmpty(pipeline.EnumerateWeights());
        }

        using InferenceEngine engine = new("cpu");
        DuoSpeechSelection selection = DuoSpeechSelection.Resolve(null, folder);
        using (IDuoUserSpeechTranscriber transcriber = await selection.OpenAsync(engine, CancellationToken.None))
        {
            transcriber.PlaceWeights();
            Random random = new(5);
            float[] loud = [.. Enumerable.Range(0, IDuoUserSpeechTranscriber.MinChunkSamples).Select(_ => (float)(random.NextDouble() - 0.5))];
            DuoUserSpeechChunk chunk = transcriber.Step(loud);
            Assert.Equal("tiny-whisper", chunk.Model);
            Assert.False(chunk.DecodeSkipped);
        }

        // Another folder: the engine keeps the loaded runner under the first folder's path.
        string broken = Path.Combine(_root, "broken-whisper");
        Directory.CreateDirectory(broken);
        foreach (string file in Directory.GetFiles(folder))
        {
            File.Copy(file, Path.Combine(broken, Path.GetFileName(file)));
        }
        File.WriteAllBytes(Path.Combine(broken, "model.safetensors"), [1, 2, 3]);
        DuoSpeechModelException refused = await Assert.ThrowsAsync<DuoSpeechModelException>(() =>
            DuoSpeechSelection.Resolve(null, broken).OpenAsync(engine, CancellationToken.None));
        Assert.StartsWith("The whisper speech model 'broken-whisper' did not open", refused.Message, StringComparison.Ordinal);
        Assert.DoesNotContain(_root, refused.Message, StringComparison.Ordinal);
    }

    /// <summary>Qwen3-ASR's files present but not loadable (empty shards) are refused at open without a path.</summary>
    [Fact]
    public async Task AQwen3AsrFolderThatDoesNotLoad_IsRefusedWithoutAPath()
    {
        using InferenceEngine engine = new("cpu");
        DuoSpeechModelException refused = await Assert.ThrowsAsync<DuoSpeechModelException>(() =>
            DuoSpeechSelection.Resolve("qwen3-asr", SpeechFolder()).OpenAsync(engine, CancellationToken.None));
        Assert.StartsWith("The qwen3-asr speech model 'speech' did not open", refused.Message, StringComparison.Ordinal);
        Assert.DoesNotContain(_root, refused.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(null, "whispr:base", "Speech model 'whispr:base' is neither a Whisper id")]
    [InlineData(null, "moonshine:tiny", "Speech model 'moonshine:tiny' is neither a Whisper id")]
    [InlineData("deepspeech", "whisper:base", "Unknown speech engine 'deepspeech'; use whisper or qwen3-asr.")]
    [InlineData(null, @"whisper:a/..\..\..\x", @"Speech model 'whisper:a/..\..\..\x' does not name a Whisper repo folder")]
    [InlineData(null, "whisper:a/../../x", "Speech model 'whisper:a/../../x' does not name a Whisper repo folder")]
    public void UnknownReferencesAndEngines_AreRefused(string? engine, string reference, string expected) =>
        Assert.StartsWith(expected, DuoSpeechSelection.Refusal(engine, reference), StringComparison.Ordinal);

    /// <summary>A speech device places Qwen3-ASR: one device, or the recogniser's and the aligner's; the entries are kept as given, lower-cased.</summary>
    [Theory]
    [InlineData("1", "1", null)]
    [InlineData("CUDA:1", "cuda:1", null)]
    [InlineData("0, cpu", "0", "cpu")]
    [InlineData("vulkan:0,cuda:1", "vulkan:0", "cuda:1")]
    [InlineData("cpu", "cpu", null)]
    public void ASpeechDevice_PlacesQwen3Asr(string device, string recognizer, string? aligner)
    {
        DuoSpeechSelection selection = DuoSpeechSelection.Resolve("qwen3-asr", SpeechFolder(), device);
        Assert.Equal((recognizer, aligner), (selection.RecognizerDevice, selection.AlignerDevice));
        Assert.Null(DuoSpeechSelection.Resolve("qwen3-asr", SpeechFolder()).RecognizerDevice);
    }

    /// <summary>A device that is not one, three of them, or any device for Whisper is refused with one message, before the files are looked at.</summary>
    [Theory]
    [InlineData("qwen3-asr", "auto", "Speech device 'auto' is not a device")]
    [InlineData("qwen3-asr", "", "Speech device '' is not a device")]
    [InlineData("qwen3-asr", "cuda:x", "Speech device 'cuda:x' is not a device")]
    [InlineData("qwen3-asr", "cpu:1", "Speech device 'cpu:1' is not a device")]
    [InlineData("qwen3-asr", "123", "Speech device '123' is not a device")]
    [InlineData("qwen3-asr", "-1", "Speech device '-1' is not a device")]
    [InlineData("qwen3-asr", "0,1,cpu", "Speech device '0,1,cpu' is not a device")]
    [InlineData("qwen3-asr", "gpu1", "Speech device 'gpu1' is not a device")]
    [InlineData(null, "1", "A speech device places qwen3-asr only; whisper runs on the engine's device.")]
    public void ASpeechDeviceThatIsNotOne_IsRefused(string? engine, string device, string expected)
    {
        string reference = engine is null ? WhisperFolder(Path.Combine(_root, "w")) : SpeechFolder();
        Assert.StartsWith(expected, DuoSpeechSelection.Refusal(engine, reference, device), StringComparison.Ordinal);
        ArgumentException refused = Assert.Throws<ArgumentException>(() => DuoSpeechSelection.Resolve(engine, "no-such-folder", device));
        Assert.Equal("device", refused.ParamName);
    }

    /// <summary>An ordinal takes the engine's GPU kind; a selector is kept; an ordinal on a CPU engine is refused naming the forms that work.</summary>
    [Fact]
    public void AnOrdinal_TakesTheEnginesGpuKind()
    {
        Assert.Equal("cuda:1", DuoSpeechSelection.DeviceSelector("1", DeviceKind.Cuda(0)));
        Assert.Equal("vulkan:0", DuoSpeechSelection.DeviceSelector("0", DeviceKind.Vulkan(1)));
        Assert.Equal("cpu", DuoSpeechSelection.DeviceSelector("CPU", DeviceKind.Cuda(0)));
        Assert.Equal("cuda:1", DuoSpeechSelection.DeviceSelector("cuda:1", DeviceKind.Cpu));
        Assert.StartsWith("Speech device '1' is an ordinal, but the engine runs on cpu",
            Assert.Throws<ArgumentException>(() => DuoSpeechSelection.DeviceSelector("1", DeviceKind.Cpu)).Message, StringComparison.Ordinal);
    }

    /// <summary>The service refuses a device without a model, as the CLI and the HTTP gate do.</summary>
    [Fact]
    public async Task TheService_RefusesASpeechDeviceWithoutAModel()
    {
        using DuoConversationRelease release = new();
        using InferenceEngine engine = new("cpu");
        ArgumentException refused = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.DuoConversations.OpenAsync(Request(release) with { SpeechDevice = "1" }));
        Assert.StartsWith("A speech device needs a speech model", refused.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("whisper:base", true)]
    [InlineData("distilwhisper", true)]
    [InlineData("whisper/base", false)]
    [InlineData("audio/stt/openai--whisper-base", false)]
    [InlineData("moonshine:tiny", false)]
    [InlineData("coheretranscribe", false)]
    [InlineData("coheretranscribenano", false)]
    [InlineData("coheretranscribe:nano", false)]
    public void IdsAndFoldersAreToldApartBySyntax(string reference, bool id) => Assert.Equal(id, DuoSpeechSelection.IsWhisperId(reference));

    /// <summary>The service resolves through the same code before anything loads, so an unknown reference, an unknown engine and a missing id give the
    /// resolver's own message; an engine without a model is refused too.</summary>
    [Fact]
    public async Task TheService_RefusesWithTheResolversMessage_BeforeAnythingLoads()
    {
        using DuoConversationRelease release = new();
        using InferenceEngine engine = new("cpu");
        foreach ((string? speechEngine, string model) in new (string?, string)[] { (null, "whispr:base"), ("deepspeech", "whisper:base"), (null, "whisper:base") })
        {
            Exception refused = await Assert.ThrowsAnyAsync<Exception>(() =>
                engine.DuoConversations.OpenAsync(Request(release) with { SpeechEngine = speechEngine, SpeechModel = model }));
            Assert.Equal(DuoSpeechSelection.Refusal(speechEngine, model), refused.Message);
        }
        ArgumentException alone = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.DuoConversations.OpenAsync(Request(release) with { SpeechEngine = "qwen3-asr" }));
        Assert.StartsWith("A speech engine needs a speech model", alone.Message, StringComparison.Ordinal);
    }

    /// <summary>The service opens the selection it resolved, for each engine, and the session hears a spoken turn through it.</summary>
    [Theory]
    [InlineData("qwen3-asr")]
    [InlineData("whisper")]
    public async Task TheService_OpensTheResolvedSelection(string speechEngine)
    {
        using DuoConversationRelease release = new();
        string model = speechEngine == DuoSpeechSelection.Qwen3Asr ? SpeechFolder() : "whisper:base";
        if (speechEngine == DuoSpeechSelection.Whisper)
        {
            WhisperFolder(Path.Combine(_root, "audio", "stt", "openai--whisper-base"));
        }
        using InferenceEngine engine = new("cpu");
        DuoSpeechSelection? opened = null;
        DuoScriptedTranscriber heard = new([("hello", 0.1, 0.5)]);
        DuoConversationService service = new(engine)
        {
            TranscriberFactory = (selection, _, _) =>
            {
                opened = selection;
                return Task.FromResult<IDuoUserSpeechTranscriber>(heard);
            },
        };
        using (DuoConversationSession session = await service.OpenAsync(Request(release) with { SpeechEngine = speechEngine, SpeechModel = model }))
        {
            Assert.True(session.CanHearSpeech);
            session.Push(DuoUserTurn.FromSpeech(0, new float[16_000]));
            Assert.True(heard.Steps > 0);
        }

        Assert.NotNull(opened);
        Assert.Equal(speechEngine, opened.Engine);
        Assert.Equal(speechEngine == DuoSpeechSelection.Whisper ? "openai/whisper-base" : null, opened.WhisperRepo);
        Assert.True(heard.Disposed);
    }

    /// <summary>whisper:base resolved under a models root that holds it, opened and run over the saved clip: the id route reads the folder from
    /// disk as the folder route does.</summary>
    [WhisperBaseUnderAudioRootFact]
    [Trait("Category", "Integration")]
    public async Task AWhisperIdOnDisk_OpensFromItsFolderAndHears()
    {
        KnobStore.Set(EngineKnobs.ModelsRoot, Path.GetDirectoryName(AudioModelCache.CacheRoot)!);
        DuoSpeechSelection selection = DuoSpeechSelection.Resolve(null, "whisper:base");
        using InferenceEngine engine = new("cpu");
        using IDuoUserSpeechTranscriber transcriber = await selection.OpenAsync(engine, CancellationToken.None);
        float[] stream = DuoUserSpeechFixture.Stream(0.9, 2.0);
        List<DuoUserSpeechWord> words = [];
        for (int offset = 0, index = 0; offset + DuoUserSpeechFixture.ChunkLength(index) <= stream.Length; index++)
        {
            words.AddRange(transcriber.Step(stream.AsSpan(offset, DuoUserSpeechFixture.ChunkLength(index))).NewlyFinal);
            offset += DuoUserSpeechFixture.ChunkLength(index);
        }
        words.AddRange(transcriber.Flush());
        Assert.Contains("kitchen", DuoUserSpeechFixture.Letters(string.Concat(words.Select(w => w.Text))), StringComparison.Ordinal);
    }

    private static DuoConversationRequest Request(DuoConversationRelease release) => new()
    {
        Model = ModelResolver.Resolve(DuoConversationRelease.Family, release.Release, Modality.Video), Portrait = DuoConversationRelease.Portrait(),
        Description = "A tiny test assistant.", Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size, Steps = DuoReleaseFixture.Steps,
        MaxNewTokens = 3, MaxIntentTokens = 4096,
    };

    private static string WhisperFolder(string folder) => DuoSpeechFolders.Whisper(folder);

    private string SpeechFolder() => DuoSpeechFolders.Speech(Path.Combine(_root, "Duo", "speech"));
}

/// <summary>Skips unless whisper-base is in the audio cache and that cache is the <c>audio</c> folder of a models root, so the id can be resolved
/// under that root without copying or downloading anything.</summary>
public sealed class WhisperBaseUnderAudioRootFactAttribute : FactAttribute
{
    public WhisperBaseUnderAudioRootFactAttribute()
    {
        if (!File.Exists(WhisperDuoUserSpeechRealWeightsTests.WeightsPath))
        {
            Skip = "SKIPPED: whisper-base is not in the model cache; the id route on real weights did not run.";
        }
        else if (!string.Equals(Path.GetFileName(Path.TrimEndingDirectorySeparator(AudioModelCache.CacheRoot)), "audio", StringComparison.OrdinalIgnoreCase))
        {
            Skip = "SKIPPED: the audio cache is not a models root's audio folder; the id route on real weights did not run.";
        }
    }
}