using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The checks a music request passes before any model loads: the inputs a family reads, and its duration limit.</summary>
public sealed class MusicRequestChecksTests
{
    private static readonly AudioClip Clip = new() { Data = [1, 2, 3] };

    public static TheoryData<string> Families() => [.. MusicRecipeRegistry.DefaultNames];

    public static TheoryData<string> LimitedFamilies() =>
        [.. MusicRecipeRegistry.DefaultNames.Where(name => MusicRecipeRegistry.Resolve(name)!.Constraints.MaxDurationSeconds is not null)];

    private static IMusicRecipe Recipe(string family) => MusicRecipeRegistry.Resolve(family)!;

    [Theory]
    [MemberData(nameof(Families))]
    public void EveryBuiltInRecipeDeclaresItsInputs(string family) =>
        Assert.NotNull(Recipe(family).Constraints.Inputs);

    [Theory]
    [MemberData(nameof(Families))]
    public void TheRequestsAnUntouchedConsumerBuildsAreNeitherRefusedNorReported(string family)
    {
        IMusicRecipe recipe = Recipe(family);
        foreach (MusicRequest request in new[]
        {
            MusicConsumerRequests.AudioLab(), MusicConsumerRequests.SwarmBackend(), MusicConsumerRequests.Cli(),
        })
        {
            Assert.Empty(MusicRequestValidator.CheckInputs(family, recipe, request));
            MusicRequestValidator.CheckDuration(family, recipe.Constraints, request with { Duration = recipe.Defaults.Duration });
        }
    }

    [Theory]
    [InlineData("musicgen", nameof(MusicRequest.Cover))]
    [InlineData("musicgen", nameof(MusicRequest.Continuation))]
    [InlineData("heartmula", nameof(MusicRequest.Repaint))]
    [InlineData("yue2", nameof(MusicRequest.ReferenceAudio))]
    [InlineData("yue2", nameof(MusicRequest.ReferenceVocal))]
    [InlineData("yue2", nameof(MusicRequest.ReferenceInstrumental))]
    [InlineData("stableaudio", nameof(MusicRequest.Video))]
    [InlineData("yue2", nameof(MusicRequest.Loras))]
    [InlineData("acestep", nameof(MusicRequest.Loras))]
    public void AnInputTheFamilyCannotHonourIsRefusedByNameWithTheModel(string family, string input)
    {
        MusicRequest request = MusicConsumerRequests.AudioLab() with { Genre = "pop" };
        request = input switch
        {
            nameof(MusicRequest.Cover) => request with { Cover = Clip },
            nameof(MusicRequest.Continuation) => request with { Continuation = Clip },
            nameof(MusicRequest.Repaint) => request with { Repaint = Clip },
            nameof(MusicRequest.ReferenceAudio) => request with { ReferenceAudio = Clip },
            nameof(MusicRequest.ReferenceVocal) => request with { ReferenceVocal = Clip },
            nameof(MusicRequest.ReferenceInstrumental) => request with { ReferenceInstrumental = Clip },
            nameof(MusicRequest.Video) => request with { Video = new VideoClip { Data = [1] } },
            _ => request with { Loras = new LoraStack { Entries = [new LoraEntry { Model = "x", Weight = 1 }] } },
        };

        NotSupportedException error = Assert.Throws<NotSupportedException>(
            () => MusicRequestValidator.CheckInputs(family, Recipe(family), request));

        Assert.Contains(input, error.Message);
        Assert.Contains($"'{family}'", error.Message);
    }

    [Fact]
    public void AnEmptyClipAndAnEmptyLoraStackCountAsUnset()
    {
        MusicRequest request = new()
        {
            Prompt = "a song",
            Cover = new AudioClip { Data = [] },
            Video = new VideoClip { Data = [] },
            Loras = new LoraStack { Entries = [] },
        };

        Assert.Empty(MusicRequestValidator.CheckInputs("musicgen", Recipe("musicgen"), request));
    }

    [Fact]
    public void AFamilyThatReadsAnInputTakesIt()
    {
        MusicRequest loras = new() { Prompt = "a song", Loras = new LoraStack { Entries = [new LoraEntry { Model = "x", Weight = 1 }] } };

        Assert.Empty(MusicRequestValidator.CheckInputs("minimaxmusic3", Recipe("minimaxmusic3"), loras));
        Assert.Empty(MusicRequestValidator.CheckInputs("acestep", Recipe("acestep"), new MusicRequest { Prompt = "a", Cover = Clip }));
    }

    [Fact]
    public void SettingsTheFamilyDoesNotReadAreReportedNotRefused()
    {
        MusicRequest request = MusicConsumerRequests.SwarmBackend() with
        {
            NegativePrompt = "noise", Bpm = 120, KeyScale = "C major", Shift = 3, InferMethod = "sde", TopP = 0.9, Temperature = 0.8,
            LmModel = "0.6b", Yue2Cot = "full", UseErgTag = true, CfgIntervalStart = 0.2,
        };

        IReadOnlyList<string> ignored = MusicRequestValidator.CheckInputs("musicgen", Recipe("musicgen"), request);

        string[] expected =
        [
            nameof(MusicRequest.NegativePrompt), nameof(MusicRequest.InferMethod), nameof(MusicRequest.Shift),
            nameof(MusicRequest.UseErgTag), nameof(MusicRequest.CfgIntervalStart), nameof(MusicRequest.Bpm),
            nameof(MusicRequest.KeyScale), nameof(MusicRequest.LmModel), nameof(MusicRequest.Yue2Cot),
        ];
        Assert.Equal(expected.Order(), ignored.Order());
    }

    [Fact]
    public void DependentSettingsAndNeutralValuesStayQuietWhileTheirParentIsUnset()
    {
        MusicRequest request = new()
        {
            Prompt = "a song", CoverStrength = 0.5, RepaintStart = 3, RepaintEnd = 9, ReferenceStartSeconds = 0, ReferenceEndSeconds = 30,
            LmModel = "none", Thinking = true, LmTemperature = 0.85, CfgIntervalStart = 0, CfgIntervalEnd = 1, MaskAwayClip = false,
        };

        Assert.Empty(MusicRequestValidator.CheckInputs("musicgen", Recipe("musicgen"), request));
    }

    [Fact]
    public void ARecipeThatDeclaresNoInputsPassesEverything()
    {
        IMusicRecipe undeclared = new Undeclared();
        MusicRequest request = new() { Prompt = "a", Cover = Clip, Bpm = 1 };

        Assert.Empty(MusicRequestValidator.CheckInputs("undeclared", undeclared, request));
        MusicRequestValidator.RequireScorePlanning("undeclared", undeclared, "plan a score");
    }

    [Fact]
    public void ScorePlanningIsRefusedOnAFamilyWithoutOne()
    {
        MusicRequestValidator.RequireScorePlanning("yue2", Recipe("yue2"), "plan a score");

        NotSupportedException error = Assert.Throws<NotSupportedException>(
            () => MusicRequestValidator.RequireScorePlanning("musicgen", Recipe("musicgen"), "plan a score"));
        Assert.Contains("'musicgen'", error.Message);
    }

    [Theory]
    [MemberData(nameof(LimitedFamilies))]
    public void ADurationPastTheLimitIsRefusedNamingTheModelTheLimitAndTheRequest(string family)
    {
        IMusicRecipe recipe = Recipe(family);
        double max = recipe.Constraints.MaxDurationSeconds!.Value;
        MusicRequestValidator.CheckDuration(family, recipe.Constraints, new MusicRequest { Prompt = "a", Duration = max });

        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(
            () => MusicRequestValidator.CheckDuration(family, recipe.Constraints, new MusicRequest { Prompt = "a", Duration = max + 1 }));

        Assert.Contains($"'{family}'", error.Message);
        Assert.Contains((max + 1).ToString("0.###", System.Globalization.CultureInfo.InvariantCulture), error.Message);
        Assert.Contains(max.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture), error.Message);
    }

    [Fact]
    public void AceStepV1RunsUnderItsOwn240SecondLimitAndEveryOtherVariantUnderTheFamilys()
    {
        IMusicRecipe ace = Recipe("acestep");

        Assert.Equal(240, ace.ConstraintsFor("v1").MaxDurationSeconds);
        Assert.Equal(600, ace.ConstraintsFor("turbo").MaxDurationSeconds);
        Assert.Equal(ace.Constraints.Inputs, ace.ConstraintsFor("v1").Inputs);
        foreach (string family in MusicRecipeRegistry.DefaultNames.Where(name => name != "acestep"))
        {
            Assert.Same(Recipe(family).Constraints, Recipe(family).ConstraintsFor("anything"));
        }
        Assert.Empty(RecipeRegistryValidator.Problems(ace));
    }

    private sealed class Undeclared : IMusicRecipe
    {
        public string Name => "undeclared";

        public bool Matches(string familyId) => familyId == Name;

        public MusicDefaults Defaults { get; } = new() { Duration = 10 };

        public MusicConstraints Constraints { get; } = new();
    }
}
