using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>A request the family cannot run is refused before any model loads. The spec points at a small file that is no model, so
/// a check that comes too late fails while loading it, and nothing can be downloaded.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class MusicServiceChecksTests : IDisposable
{
    private static readonly AudioClip Clip = new() { Data = [1, 2, 3] };

    private readonly string _folder = Directory.CreateTempSubdirectory("music-checks").FullName;
    private readonly InferenceEngine _engine = new("cpu");

    public void Dispose()
    {
        _engine.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    private ModelSpec Spec(string family)
    {
        string path = Path.Combine(_folder, "not-a-model.safetensors");
        File.WriteAllText(path, "not a model");
        return new ModelSpec { Requested = family, Modality = Modality.Music, LocalPath = path };
    }

    /// <summary>A real safetensors file holding only the named tensors (one float each), so a header sniff reads it and nothing else can.</summary>
    private string Safetensors(string name, params string[] keys)
    {
        string header = "{" + string.Join(",", keys.Select((key, i) => $"\"{key}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{i * 4},{(i + 1) * 4}]}}")) + "}";
        byte[] json = System.Text.Encoding.UTF8.GetBytes(header);
        using FileStream file = File.Create(Path.Combine(_folder, name));
        file.Write(BitConverter.GetBytes((long)json.Length));
        file.Write(json);
        file.Write(new byte[keys.Length * 4]);
        return file.Name;
    }

    private static ModelSpec Placed(string path) => new() { Requested = "acestep", Modality = Modality.Music, LocalPath = path };

    private static MusicRequest Request() => new() { Prompt = "[verse]\nla la", Genre = "pop", Duration = 10 };

    [Fact]
    public async Task ABadPlanningModeIsAnArgumentErrorBeforeAnyLoad()
    {
        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(
            () => _engine.Music.GenerateAsync(Spec("yue2"), Request() with { Yue2Cot = "sideways" }));

        Assert.IsNotType<NotSupportedException>(error);
        Assert.Contains("sideways", error.Message);
    }

    [Fact]
    public async Task ABadSamplerValueIsRefusedBeforeAnyLoad()
    {
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(
            () => _engine.Music.GenerateAsync(Spec("yue2"), Request() with { Temperature = -1 }));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(
            () => _engine.Music.PlanScoreAsync(Spec("yue2"), Request() with { Yue2AbcTopK = -5 }));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(
            () => _engine.Music.BudgetAsync(Spec("yue2"), Request() with { Yue2AbcMaxTokens = -1 }));
    }

    [Fact]
    public async Task ADurationPastTheLimitIsRefusedBeforeAnyLoadAndNotClamped()
    {
        ArgumentOutOfRangeException error = await Assert.ThrowsAsync<ArgumentOutOfRangeException>(
            () => _engine.Music.GenerateAsync(Spec("yue2"), Request() with { Duration = 901 }));

        Assert.Contains("'yue2'", error.Message);
        Assert.Contains("900", error.Message);
        Assert.Contains("901", error.Message);
    }

    [Fact]
    public async Task ScoreAndBudgetRefuseAnEditInputTheFamilyDoesNotRead()
    {
        await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.PlanScoreAsync(Spec("yue2"), Request() with { Cover = Clip }));
        await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.BudgetAsync(Spec("yue2"), Request() with { Cover = Clip }));
        await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.PlanScoreAsync(Spec("musicgen"), Request()));
    }

    [Theory]
    [InlineData("acemusicflash")]
    [InlineData("musicgen")]
    public void AnUnknownCleanupWordIsAnArgumentErrorOnEveryFamily(string family)
    {
        ArgumentException error = Assert.Throws<ArgumentException>(
            () => _engine.Music.Validate(Spec(family), Request() with { Cleanup = "medium" }));
        Assert.Contains("Cleanup", error.Message);
        Assert.Contains("off, buzz, light or strong", error.Message);
    }

    [Fact]
    public void WhatAceMusicFlashCannotDoIsRefusedBeforeTheLoad()
    {
        MusicRequest request = Request();
        _engine.Music.Validate(Spec("acemusicflash"), request with { WholeSong = true, Cleanup = "buzz", Yue2Cot = "full" });
        Assert.Throws<ArgumentException>(() => _engine.Music.Validate(Spec("acemusicflash"), request with { Genre = " " }));
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(Spec("acemusicflash"), request with { Yue2Abc = "X:1" }));
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(Spec("acemusicflash"), request with { Yue2AbcMaxTokens = 100 }));
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(Spec("acemusicflash"), request with { Yue2Cot = "melody" }));
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(Spec("acemusicflash"), request with { NegativePrompt = "noise" }));
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(Spec("acemusicflash"), request with { CfgScale = 4 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.Music.Validate(Spec("acemusicflash"), request with { Duration = 601 }));
    }

    /// <summary>What only the model knows to be wrong, and what used to come out after the download or after the whole plan.</summary>
    [Fact]
    public async Task ABadValueForAceMusicFlashIsRefusedBeforeTheLoad()
    {
        MusicRequest request = Request();
        (string Name, MusicRequest Bad)[] cases =
        [
            ("Bpm", request with { Bpm = 301 }),
            ("Bpm", request with { Bpm = 0 }),
            ("Language", request with { VocalLanguage = "english" }),
            ("KeyScale", request with { KeyScale = "C\nbpm: 1" }),
            ("Temperature", request with { Temperature = 0.01 }),
            ("Temperature", request with { LmTemperature = 0.01 }),
            ("Temperature", request with { Yue2Cot = "full", Yue2AbcTemperature = 0.01 }),
            ("Lyrics", request with { Prompt = new string('a', 4097) }),
            ("shift", request with { Shift = 0 }),
            ("shift", request with { Shift = -1 }),
            ("shift", request with { Shift = double.NaN }),
            ("shift", request with { Shift = double.PositiveInfinity }),
            ("shift", request with { Shift = 1e300 }),
        ];
        foreach ((string name, MusicRequest bad) in cases)
        {
            ArgumentException error = await Assert.ThrowsAnyAsync<ArgumentException>(() => _engine.Music.GenerateAsync(Spec("acemusicflash"), bad));
            Assert.Equal(name, error.ParamName);
        }
        NotSupportedException unused = await Assert.ThrowsAsync<NotSupportedException>(
            () => _engine.Music.GenerateAsync(Spec("acemusicflash"), request with { Yue2AbcTopK = 10 }));
        Assert.Contains("without the score", unused.Message);
    }

    /// <summary>ACE Music V1 Flash writes a score only on the way to audio; YuE2 can return its score, or the budget, alone.</summary>
    [Fact]
    public async Task AScoreOrABudgetAloneNeedsAFamilyThatCanReturnIt()
    {
        MusicRequest request = Request() with { Yue2Cot = "full" };
        _engine.Music.Validate(Spec("acemusicflash"), request);
        foreach (NotSupportedException error in (NotSupportedException[])
        [
            Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(Spec("acemusicflash"), request, scoreOnly: true)),
            await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.PlanScoreAsync(Spec("acemusicflash"), request)),
            await Assert.ThrowsAsync<NotSupportedException>(() => _engine.Music.BudgetAsync(Spec("acemusicflash"), request)),
        ]) Assert.Contains("on the way to audio", error.Message);

        _engine.Music.Validate(Spec("yue2"), request, scoreOnly: true);
        // Past the checks, both passes end at the load of the file that is no model.
        foreach (Exception error in (Exception[])
        [
            await Assert.ThrowsAnyAsync<Exception>(() => _engine.Music.PlanScoreAsync(Spec("yue2"), request)),
            await Assert.ThrowsAnyAsync<Exception>(() => _engine.Music.BudgetAsync(Spec("yue2"), request)),
        ]) Assert.DoesNotContain("music family", error.Message);
    }

    /// <summary>An empty clip is an unset one in every family.</summary>
    [Fact]
    public void AnEmptyClipIsUnsetForAceMusicFlash()
    {
        _engine.Music.Validate(Spec("acemusicflash"), Request() with { ReferenceAudio = new AudioClip { Data = [] } });
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(Spec("acemusicflash"), Request() with { ReferenceAudio = Clip }));
    }

    [Fact]
    public async Task TwoEditModesAtOnceStayAnArgumentError()
    {
        await Assert.ThrowsAsync<ArgumentException>(
            () => _engine.Music.GenerateAsync(Spec("acestep"), Request() with { Cover = Clip, Repaint = Clip }));
    }

    [Fact]
    public async Task EverythingTheFamilyIgnoredIsOneWarningLineAndOneResultNote()
    {
        List<string> warnings = [];
        Logs.SetLogger((level, message) =>
        {
            if (level == LogLevel.Warning) lock (warnings) warnings.Add(message);
        });
        try
        {
            MusicRequest request = Request() with { NegativePrompt = "noise", Bpm = 90, KeyScale = "C major", Shift = 2, VocalLanguage = "de" };

            await Assert.ThrowsAnyAsync<Exception>(() => _engine.Music.GenerateAsync(Spec("yue2"), request));

            string line = Assert.Single(warnings, w => w.Contains("does not read"));
            foreach (string name in (string[])["NegativePrompt", "Bpm", "KeyScale", "Shift", "VocalLanguage"])
            {
                Assert.Contains(name, line);
            }
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
    }

    [Fact]
    public void ValidateRunsTheGenerateChecksWithoutLoadingOrWarning()
    {
        List<string> warnings = [];
        Logs.SetLogger((level, message) =>
        {
            if (level == LogLevel.Warning) lock (warnings) warnings.Add(message);
        });
        try
        {
            ModelSpec musicgen = new() { Requested = "musicgen", Modality = Modality.Music };

            _engine.Music.Validate(musicgen, Request() with { Duration = 30, NegativePrompt = "noise" });

            Assert.DoesNotContain(warnings, w => w.Contains("does not read"));
            Assert.Throws<ArgumentOutOfRangeException>(() => _engine.Music.Validate(musicgen, Request() with { Duration = 31 }));
            Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(musicgen, Request() with { Cover = Clip }));
            Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(musicgen, Request(), scoreOnly: true));
            Assert.Throws<ArgumentException>(() => _engine.Music.Validate(Spec("yue2"), Request() with { Yue2Cot = "sideways" }));
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
    }

    [Fact]
    public void ACoverOrRepaintOnACatalogVariantTakesItsLengthFromTheSource()
    {
        ModelSpec ace = new() { Requested = "acestep:turbo", Modality = Modality.Music };

        _engine.Music.Validate(ace, Request() with { Duration = 700, Cover = Clip });
        _engine.Music.Validate(ace, Request() with { Duration = 700, Repaint = Clip, RepaintStart = 0, RepaintEnd = 5 });
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.Music.Validate(ace, Request() with { Duration = 700, Continuation = Clip }));
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.Music.Validate(ace, Request() with { Duration = 700 }));
    }

    [Fact]
    public void APlacedV1FileRunsUnderTheV1LimitAndInputsBeforeItIsLoaded()
    {
        ModelSpec v1 = Placed(Safetensors("v1.safetensors", "model.diffusion_model.lyric_embs.weight"));
        ModelSpec v15 = Placed(Safetensors("v15.safetensors", "decoder.layers.0.weight"));

        _engine.Music.Validate(v1, Request() with { Duration = 240 });
        ArgumentOutOfRangeException tooLong = Assert.Throws<ArgumentOutOfRangeException>(
            () => _engine.Music.Validate(v1, Request() with { Duration = 300 }));
        Assert.Contains("240", tooLong.Message);
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(v1, Request() with { Cover = Clip }));
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(v1, Request() with { LmModel = "0.6b" }));
        _engine.Music.Validate(v1, Request() with { UseErgTag = true });

        _engine.Music.Validate(v15, Request() with { Duration = 300, LmModel = "0.6b" });
        _engine.Music.Validate(v15, Request() with { Duration = 700, Cover = Clip });
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(v15, Request() with { UseErgTag = true }));
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.Music.Validate(v15, Request() with { Duration = 601 }));
    }

    [Fact]
    public void AMissingOrUnreadablePlacedFileFallsBackToTheFamilyLimitsAndLeavesTheLoadToReportIt()
    {
        ModelSpec missing = Placed(Path.Combine(_folder, "absent.safetensors"));
        ModelSpec garbage = Placed(Spec("acestep").LocalPath!);

        _engine.Music.Validate(missing, Request() with { Duration = 300 });
        _engine.Music.Validate(garbage, Request() with { Duration = 300 });
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.Music.Validate(missing, Request() with { Duration = 601 }));
    }

    [Fact]
    public void AcestepRefusesItsOwnBadValuesBeforeAnyLoadWithTheRightKindOfError()
    {
        ModelSpec v1 = Placed(Safetensors("v1b.safetensors", "model.diffusion_model.lyric_embs.weight"));
        ModelSpec v15 = Placed(Safetensors("v15b.safetensors", "decoder.layers.0.weight"));

        ArgumentException v1Guidance = Assert.Throws<ArgumentException>(() => _engine.Music.Validate(v1, Request() with { GuidanceType = "zzz" }));
        Assert.Equal(nameof(MusicRequest.GuidanceType), v1Guidance.ParamName);
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(v1, Request() with { GuidanceType = "adg" }));
        _engine.Music.Validate(v1, Request() with { GuidanceType = "CFG", InferMethod = "Heun" });
        Assert.Throws<ArgumentException>(() => _engine.Music.Validate(v1, Request() with { InferMethod = "dpm" }));

        Assert.Throws<ArgumentException>(() => _engine.Music.Validate(v15, Request() with { GuidanceType = "zzz" }));
        _engine.Music.Validate(v15, Request() with { GuidanceType = "adg" });
        Assert.Throws<NotSupportedException>(() => _engine.Music.Validate(v15, Request() with { LmModel = "0.6b", Cover = Clip }));
        _engine.Music.Validate(v15, Request() with { LmModel = "None", Cover = Clip });
        _engine.Music.Validate(v15, Request() with { LmModel = " DISABLED ", Cover = Clip });
        Assert.Throws<ArgumentException>(() => _engine.Music.Validate(v15, Request() with { Repaint = Clip, RepaintStart = 5, RepaintEnd = 5 }));
        Assert.Throws<ArgumentException>(() => _engine.Music.Validate(v15, Request() with { Repaint = Clip, RepaintStart = -1, RepaintEnd = 4 }));
        _engine.Music.Validate(v15, Request() with { Repaint = Clip, RepaintStart = 1, RepaintEnd = 4 });
    }

    [Fact]
    public void TheResultNoteListsTheIgnoredNamesAndIsAbsentWhenNothingWasIgnored()
    {
        MusicAudio audio = MusicAudio.Mono([0.1f]) with { Meta = new Dictionary<string, string> { ["model"] = "shadow", ["abc"] = "X:1" } };

        Dictionary<string, string> none = MusicService.BuildMeta("key", 7, audio, []);
        Dictionary<string, string> some = MusicService.BuildMeta("key", 7, audio, ["Bpm", "Shift"]);

        Assert.False(none.ContainsKey("ignoredInputs"));
        Assert.Equal("Bpm,Shift", some["ignoredInputs"]);
        Assert.Equal("key", some["model"]);
        Assert.Equal("X:1", some["abc"]);
    }

    [Fact]
    public void ACheckpointIsReadOnlyForALoraRequestOnAFamilyThatReadsLoras()
    {
        LoraStack loras = new() { Entries = [new LoraEntry { Model = "adapter.safetensors", Weight = 1 }] };

        // yue2 reads LoRAs, so its local file is read at the header: the file is no checkpoint and the check refuses it.
        Assert.Throws<UnsupportedModelException>(() => _engine.Music.CheckCheckpoint(Spec("yue2"), Request() with { Loras = loras }));
        // Without LoRAs nothing is read.
        _engine.Music.CheckCheckpoint(Spec("yue2"), Request());
    }

    [Fact]
    public void ACheckpointIsNotReadForAFamilyThatRefusesLoras()
    {
        LoraStack loras = new() { Entries = [new LoraEntry { Model = "adapter.safetensors", Weight = 1 }] };

        // ControlFoley does not read LoRAs; its own check refuses the request by name, so the file is not read here.
        _engine.Music.CheckCheckpoint(Spec("controlfoley"), Request() with { Loras = loras });
        _engine.Music.CheckCheckpoint(Spec("controlfoley"), Request());
    }
}
