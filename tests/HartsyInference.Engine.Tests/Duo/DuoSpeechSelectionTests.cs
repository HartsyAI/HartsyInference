using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Pipelines;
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
        Directory.Delete(_root, recursive: true);
    }

    [Theory]
    [InlineData("whisper:base", "openai/whisper-base")]
    [InlineData("whisper", "openai/whisper-base")]
    [InlineData("Whisper:small.en", "openai/whisper-small.en")]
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

    [Theory]
    [InlineData(null, "whispr:base", "Speech model 'whispr:base' is neither a Whisper id")]
    [InlineData(null, "moonshine:tiny", "Speech model 'moonshine:tiny' is neither a Whisper id")]
    [InlineData("deepspeech", "whisper:base", "Unknown speech engine 'deepspeech'; use whisper or qwen3-asr.")]
    [InlineData(null, @"whisper:a/..\..\..\x", @"Speech model 'whisper:a/..\..\..\x' does not name a Whisper repo folder")]
    [InlineData(null, "whisper:a/../../x", "Speech model 'whisper:a/../../x' does not name a Whisper repo folder")]
    public void UnknownReferencesAndEngines_AreRefused(string? engine, string reference, string expected) =>
        Assert.StartsWith(expected, DuoSpeechSelection.Refusal(engine, reference), StringComparison.Ordinal);

    [Theory]
    [InlineData("whisper:base", true)]
    [InlineData("distilwhisper", true)]
    [InlineData("whisper/base", false)]
    [InlineData("audio/stt/openai--whisper-base", false)]
    [InlineData("moonshine:tiny", false)]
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
            TranscriberFactory = (selection, _) =>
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

    /// <summary>A folder holding the required Whisper files (empty: only their presence is checked).</summary>
    private static string WhisperFolder(string folder)
    {
        Directory.CreateDirectory(folder);
        foreach (AudioModelFile file in WhisperPipeline.ModelFiles.Where(f => f.Required))
        {
            File.WriteAllText(Path.Combine(folder, file.Name), "");
        }
        return folder;
    }

    /// <summary>A speech folder laid out as a Duo release's: recognizer/ and forced-aligner/, each with a config.json.</summary>
    private string SpeechFolder()
    {
        string speech = Path.Combine(_root, "Duo", "speech");
        foreach (string part in (string[])["recognizer", "forced-aligner"])
        {
            Directory.CreateDirectory(Path.Combine(speech, part));
            File.WriteAllText(Path.Combine(speech, part, "config.json"), "{}");
        }
        return speech;
    }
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