using HartsyInference.Core.Logging;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>A request the family cannot run is refused before any model loads. The spec points at a small file that is no model, so
/// a check that comes too late fails while loading it, and nothing can be downloaded.</summary>
[Collection("MusicLogCapture")]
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
}
