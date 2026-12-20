using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Music;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The checks a music request passes before any model loads: the inputs a family reads, and its duration limit.</summary>
public sealed class MusicRequestChecksTests
{
    private static readonly AudioClip Clip = new() { Data = [1, 2, 3] };

    public static TheoryData<string> Families() => [.. MusicRecipeRegistry.DefaultNames];

    /// <summary>Every family, and ACE-Step's v1 beside its 1.5 default: an empty variant is the family's own constraints.</summary>
    public static TheoryData<string, string> Variants()
    {
        TheoryData<string, string> data = [];
        foreach (string family in MusicRecipeRegistry.DefaultNames)
        {
            data.Add(family, string.Empty);
        }
        data.Add("acestep", AceStepMusicRecipe.V1Variant);
        return data;
    }

    public static TheoryData<string, string> LimitedVariants()
    {
        TheoryData<string, string> data = [];
        foreach (object[] row in Variants())
        {
            if (Of((string)row[0], (string)row[1]).MaxDurationSeconds is not null)
            {
                data.Add((string)row[0], (string)row[1]);
            }
        }
        return data;
    }

    private static MusicConstraints Of(string family, string variant) =>
        variant.Length == 0 ? Recipe(family).Constraints : Recipe(family).ConstraintsFor(variant);

    private static IMusicRecipe Recipe(string family) => MusicRecipeRegistry.Resolve(family)!;

    [Theory]
    [MemberData(nameof(Families))]
    public void EveryBuiltInRecipeDeclaresItsInputs(string family) =>
        Assert.NotNull(Recipe(family).Constraints.Inputs);

    [Theory]
    [MemberData(nameof(Variants))]
    public void TheRequestsAnUntouchedConsumerBuildsAreNeitherRefusedNorReported(string family, string variant)
    {
        MusicConstraints constraints = Of(family, variant);
        foreach (MusicRequest request in new[]
        {
            MusicConsumerRequests.AudioLab(), MusicConsumerRequests.SwarmBackend(), MusicConsumerRequests.Cli(),
        })
        {
            Assert.Empty(MusicRequestValidator.CheckInputs(family, constraints, request));
            MusicRequestValidator.CheckDuration(family, constraints, request with { Duration = Recipe(family).Defaults.Duration });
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
            () => MusicRequestValidator.CheckInputs(family, Recipe(family).Constraints, request));

        Assert.Contains(input, error.Message);
        Assert.Contains($"'{family}'", error.Message);
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void WholeSongIsReportedOnlyWhereItIsNotRead(string family)
    {
        MusicConstraints constraints = Recipe(family).Constraints;
        string[] expected = constraints.Inputs!.Value.HasFlag(MusicInputs.WholeSong) ? [] : [nameof(MusicRequest.WholeSong)];
        Assert.Equal(expected, MusicRequestValidator.CheckInputs(family, constraints, new MusicRequest { Prompt = "a", WholeSong = true }));
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void CleanupIsTakenOrRefusedByNameAndOffIsNeither(string family)
    {
        MusicConstraints constraints = Recipe(family).Constraints;
        MusicRequest request = MusicConsumerRequests.AudioLab() with { Genre = "pop" };
        IReadOnlyList<string> untouched = MusicRequestValidator.CheckInputs(family, constraints, request);
        foreach (string? off in (string?[])[null, "", " ", "off", "OFF"])
        {
            Assert.Equal(untouched, MusicRequestValidator.CheckInputs(family, constraints, request with { Cleanup = off }));
        }
        foreach (string level in (string[])["buzz", "light", "strong"])
        {
            if (constraints.Inputs!.Value.HasFlag(MusicInputs.Cleanup))
            {
                Assert.Equal(untouched, MusicRequestValidator.CheckInputs(family, constraints, request with { Cleanup = level }));
                continue;
            }
            string message = Assert.Throws<NotSupportedException>(
                () => MusicRequestValidator.CheckInputs(family, constraints, request with { Cleanup = level })).Message;
            Assert.Contains(nameof(MusicRequest.Cleanup), message);
            Assert.Contains("acemusicflash", message);
        }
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

        Assert.Empty(MusicRequestValidator.CheckInputs("musicgen", Recipe("musicgen").Constraints, request));
    }

    [Fact]
    public void AFamilyThatReadsAnInputTakesIt()
    {
        MusicRequest loras = new() { Prompt = "a song", Loras = new LoraStack { Entries = [new LoraEntry { Model = "x", Weight = 1 }] } };

        Assert.Empty(MusicRequestValidator.CheckInputs("minimaxmusic3", Recipe("minimaxmusic3").Constraints, loras));
        Assert.Empty(MusicRequestValidator.CheckInputs("yue2", Recipe("yue2").Constraints, loras));
        Assert.Empty(MusicRequestValidator.CheckInputs("acestep", Recipe("acestep").Constraints, new MusicRequest { Prompt = "a", Cover = Clip }));
    }

    [Fact]
    public void SettingsTheFamilyDoesNotReadAreReportedNotRefused()
    {
        MusicRequest request = MusicConsumerRequests.SwarmBackend() with
        {
            NegativePrompt = "noise", Bpm = 120, KeyScale = "C major", Shift = 3, InferMethod = "sde", TopP = 0.9, Temperature = 0.8,
            LmModel = "0.6b", Yue2Cot = "full", UseErgTag = true, CfgIntervalStart = 0.2,
        };

        IReadOnlyList<string> ignored = MusicRequestValidator.CheckInputs("musicgen", Recipe("musicgen").Constraints, request);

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

        Assert.Empty(MusicRequestValidator.CheckInputs("musicgen", Recipe("musicgen").Constraints, request));
    }

    [Fact]
    public void ARecipeThatDeclaresNoInputsPassesEverything()
    {
        IMusicRecipe undeclared = new Undeclared();
        MusicRequest request = new() { Prompt = "a", Cover = Clip, Bpm = 1 };

        Assert.Empty(MusicRequestValidator.CheckInputs("undeclared", undeclared.Constraints, request));
        MusicRequestValidator.RequireScorePlanning("undeclared", undeclared.Constraints, "plan a score");
    }

    [Fact]
    public void ScorePlanningIsRefusedOnAFamilyWithoutOne()
    {
        MusicRequestValidator.RequireScorePlanning("yue2", Recipe("yue2").Constraints, "plan a score");

        NotSupportedException error = Assert.Throws<NotSupportedException>(
            () => MusicRequestValidator.RequireScorePlanning("musicgen", Recipe("musicgen").Constraints, "plan a score"));
        Assert.Contains("'musicgen'", error.Message);
    }

    /// <summary>Reading the score's settings is not the same as returning a score without audio.</summary>
    [Theory]
    [InlineData("plan a score")]
    [InlineData("report a context budget")]
    public void AScoreAloneNeedsItsOwnFlag(string what)
    {
        MusicRequestValidator.RequireScorePlanning("yue2", Recipe("yue2").Constraints, what);
        MusicConstraints reads = new() { Inputs = MusicInputs.ScorePlanning };
        Assert.Contains(what, Assert.Throws<NotSupportedException>(() => MusicRequestValidator.RequireScorePlanning("other", reads, what)).Message);
        Assert.Empty(MusicRequestValidator.CheckInputs("other", reads, new MusicRequest { Prompt = "a", Yue2Cot = "full" }));
    }

    [Theory]
    [MemberData(nameof(LimitedVariants))]
    public void ADurationPastTheLimitIsRefusedAndTheLimitItPrintsIsItselfAccepted(string family, string variant)
    {
        MusicConstraints constraints = Of(family, variant);
        double max = constraints.MaxDurationSeconds!.Value;
        MusicRequestValidator.CheckDuration(family, constraints, new MusicRequest { Prompt = "a", Duration = max });

        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(
            () => MusicRequestValidator.CheckDuration(family, constraints, new MusicRequest { Prompt = "a", Duration = max + 1 }));

        Assert.Contains($"'{family}'", error.Message);
        Assert.Contains((max + 1).ToString("0.###", System.Globalization.CultureInfo.InvariantCulture), error.Message);
        double printed = double.Parse(System.Text.RegularExpressions.Regex.Match(error.Message, @"at most ([0-9.]+) s").Groups[1].Value,
            System.Globalization.CultureInfo.InvariantCulture);
        Assert.True(printed <= max && max - printed < 0.001, $"{family} {variant}: printed {printed}, limit {max}");
        MusicRequestValidator.CheckDuration(family, constraints, new MusicRequest { Prompt = "a", Duration = printed });
    }

    [Fact]
    public void OnlyAnInputTheFamilyDeclaresAsSettingTheLengthSkipsTheDurationLimit()
    {
        MusicConstraints declared = new() { MaxDurationSeconds = 10, Inputs = MusicInputs.Cover | MusicInputs.Genre, LengthFromSource = MusicInputs.Cover };
        MusicConstraints undeclared = declared with { LengthFromSource = MusicInputs.None };
        MusicRequest request = new() { Prompt = "a", Duration = 20, Cover = Clip };

        MusicRequestValidator.CheckDuration("made-up", declared, request);
        Assert.Throws<ArgumentOutOfRangeException>(() => MusicRequestValidator.CheckDuration("made-up", undeclared, request));
        Assert.Throws<ArgumentOutOfRangeException>(() => MusicRequestValidator.CheckDuration("made-up", declared, request with { Cover = null }));
        Assert.Equal(MusicInputs.Cover | MusicInputs.Repaint, Recipe("acestep").Constraints.LengthFromSource);
        Assert.Equal(MusicInputs.None, Of("acestep", "v1").LengthFromSource);
        Assert.Equal(MusicInputs.None, Recipe("yue2").Constraints.LengthFromSource);
    }

    [Theory]
    [InlineData(null, false)]
    [InlineData("", false)]
    [InlineData("  ", false)]
    [InlineData("none", false)]
    [InlineData("None", false)]
    [InlineData(" NONE ", false)]
    [InlineData("disabled", false)]
    [InlineData("Disabled", false)]
    [InlineData("0.6b", true)]
    [InlineData("5Hz-LM", true)]
    public void AnyCaseOfBlankNoneOrDisabledNamesNoPlanner(string? model, bool selected) =>
        Assert.Equal(selected, MusicRequestValidator.PlannerSelected(model));

    [Fact]
    public void ALimitWithMoreThanThreeDecimalsIsPrintedRoundedDown()
    {
        MusicConstraints constraints = new() { MaxDurationSeconds = 11.8886 };

        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(
            () => MusicRequestValidator.CheckDuration("x", constraints, new MusicRequest { Prompt = "a", Duration = 12 }));

        Assert.Contains("at most 11.888 s", error.Message);
    }

    [Fact]
    public void ACoverOrARepaintTakesItsLengthFromTheSourceSoDurationIsNotLimitedButAContinuationIs()
    {
        MusicConstraints ace = Recipe("acestep").Constraints;

        MusicRequestValidator.CheckDuration("acestep", ace, new MusicRequest { Prompt = "a", Duration = 700, Cover = Clip });
        MusicRequestValidator.CheckDuration("acestep", ace, new MusicRequest { Prompt = "a", Duration = 700, Repaint = Clip });
        Assert.Throws<ArgumentOutOfRangeException>(
            () => MusicRequestValidator.CheckDuration("acestep", ace, new MusicRequest { Prompt = "a", Duration = 700, Continuation = Clip }));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => MusicRequestValidator.CheckDuration("acestep", ace, new MusicRequest { Prompt = "a", Duration = 700 }));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => MusicRequestValidator.CheckDuration("acestep", ace,
                new MusicRequest { Prompt = "a", Duration = 700, Cover = new AudioClip { Data = [] } }));
    }

    [Fact]
    public void AceStepV1RunsUnderItsOwn240SecondLimitAndEveryOtherVariantUnderTheFamilys()
    {
        IMusicRecipe ace = Recipe("acestep");

        Assert.Equal(240, ace.ConstraintsFor("v1").MaxDurationSeconds);
        Assert.Equal(600, ace.ConstraintsFor("turbo").MaxDurationSeconds);
        foreach (string family in MusicRecipeRegistry.DefaultNames.Where(name => name != "acestep"))
        {
            Assert.Same(Recipe(family).Constraints, Recipe(family).ConstraintsFor("anything"));
        }
        Assert.Empty(RecipeRegistryValidator.Problems(ace));
    }

    [Theory]
    [InlineData(nameof(MusicRequest.Cover))]
    [InlineData(nameof(MusicRequest.Continuation))]
    [InlineData(nameof(MusicRequest.Repaint))]
    [InlineData(nameof(MusicRequest.LmModel))]
    public void AceStepV1RefusesWhatItsLoaderThrowsOn(string input)
    {
        MusicRequest request = input switch
        {
            nameof(MusicRequest.Cover) => new MusicRequest { Prompt = "a", Cover = Clip },
            nameof(MusicRequest.Continuation) => new MusicRequest { Prompt = "a", Continuation = Clip },
            nameof(MusicRequest.Repaint) => new MusicRequest { Prompt = "a", Repaint = Clip },
            _ => new MusicRequest { Prompt = "a", LmModel = "0.6b" },
        };

        NotSupportedException error = Assert.Throws<NotSupportedException>(
            () => MusicRequestValidator.CheckInputs("acestep", Recipe("acestep").ConstraintsFor("v1"), request));

        Assert.Contains(input, error.Message);
        MusicRequestValidator.CheckInputs("acestep", Recipe("acestep").Constraints, request with { LmModel = input == nameof(MusicRequest.LmModel) ? "0.6b" : null });
    }

    [Fact]
    public void ErgIsReadByV1AndRefusedNotReportedBy15()
    {
        MusicRequest erg = new() { Prompt = "a", UseErgTag = true, UseErgLyric = false, UseErgDiffusion = true };

        Assert.Empty(MusicRequestValidator.CheckInputs("acestep", Recipe("acestep").ConstraintsFor("v1"), erg));
        NotSupportedException error = Assert.Throws<NotSupportedException>(
            () => MusicRequestValidator.CheckInputs("acestep", Recipe("acestep").Constraints, erg));
        Assert.Contains(nameof(MusicRequest.UseErgTag), error.Message);
    }

    [Fact]
    public void AceStepV1ReportsTheSettingsOnlyThe15PipelineReads()
    {
        MusicRequest request = new() { Prompt = "a", Shift = 2, Bpm = 100, KeyScale = "C major", CfgIntervalStart = 0.3, InferSteps = 20, InferMethod = "heun" };

        IReadOnlyList<string> v1 = MusicRequestValidator.CheckInputs("acestep", Recipe("acestep").ConstraintsFor("v1"), request);
        IReadOnlyList<string> v15 = MusicRequestValidator.CheckInputs("acestep", Recipe("acestep").Constraints, request);

        Assert.Equal(new[] { "Bpm", "CfgIntervalStart", "KeyScale", "Shift" }, v1.Order());
        Assert.Empty(v15);
    }

    [Fact]
    public void TheRefusalHintNamesOtherFamiliesNeverTheOneThatRefuses()
    {
        NotSupportedException musicgen = Assert.Throws<NotSupportedException>(
            () => MusicRequestValidator.CheckInputs("musicgen", Recipe("musicgen").Constraints, new MusicRequest { Prompt = "a", Cover = Clip }));
        NotSupportedException v1 = Assert.Throws<NotSupportedException>(
            () => MusicRequestValidator.CheckInputs("acestep", Recipe("acestep").ConstraintsFor("v1"), new MusicRequest { Prompt = "a", Cover = Clip }));

        string hint = musicgen.Message[musicgen.Message.IndexOf("or select", StringComparison.Ordinal)..];
        Assert.Contains("acestep", hint);
        Assert.DoesNotContain("musicgen", hint);
        Assert.DoesNotContain("acestep", v1.Message[v1.Message.IndexOf("Drop", StringComparison.Ordinal)..]);
    }

    private sealed class Undeclared : IMusicRecipe
    {
        public string Name => "undeclared";

        public bool Matches(string familyId) => familyId == Name;

        public MusicDefaults Defaults { get; } = new() { Duration = 10 };

        public MusicConstraints Constraints { get; } = new();
    }
}
