using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>Every built-in family declares its stages as data; a run through each table is well formed.</summary>
public sealed class MusicStageTablesTests
{
    private static readonly string[] Families =
    [
        "musicgen", "audiogen", "groovamusic", "acestep", "yue", "heartmula", "minimaxmusic3", "yue2",
        "stableaudio", "stable-audio-open-1.0", "controlfoley", "acemusicflash",
    ];

    private static MusicRequest Request(string id = "yue2", MusicRequest? with = null) =>
        MusicRecipeRegistry.Resolve(id)!.Defaults.Apply(with ?? new MusicRequest { Prompt = "la" });

    public static TheoryData<string> Ids() => [.. Families];

    [Theory]
    [MemberData(nameof(Ids))]
    public void EveryFamilysTableIsMonotoneAndEndsAtOne(string id)
    {
        IReadOnlyList<(string Name, double Weight)> stages = MusicCatalog.Resolve(id).Stages(Request(id));

        Assert.NotEmpty(stages);
        Assert.All(stages, s => Assert.True(s.Weight > 0));
        Assert.Equal(stages.Count, stages.Select(s => s.Name).Distinct().Count());
        foreach (double reported in new[] { 1.0, 0.25 })
        {
            foreach (bool known in new[] { true, false })
                StagedProgressTests.AssertWellFormed(stages, StagedProgressTests.Play(stages, reported, known));
        }
    }

    [Theory]
    [InlineData(null, null, new[] { "score", "semantic", "acoustic", "decode" })]
    [InlineData("melody", null, new[] { "score", "semantic", "acoustic", "decode" })]
    [InlineData(null, "X:1\nK:C\nCDEF|", new[] { "semantic", "acoustic", "decode" })]
    [InlineData("off", null, new[] { "semantic", "acoustic", "decode" })]
    [InlineData("off", "X:1\nK:C\nCDEF|", new[] { "semantic", "acoustic", "decode" })]
    public void Yue2ListsTheScoreStageOnlyWhenItPlansOne(string? cot, string? abc, string[] expected)
    {
        MusicRequest request = Request(with: new MusicRequest { Prompt = "la", Yue2Cot = cot, Yue2Abc = abc });

        IReadOnlyList<(string Name, double Weight)> stages = MusicCatalog.Resolve("yue2").Stages(request);

        Assert.Equal(expected, stages.Select(s => s.Name));
        StagedProgressTests.AssertWellFormed(stages, StagedProgressTests.Play(stages, 0.4, knownTotal: true));
    }

    [Theory]
    [InlineData(null, new[] { "denoise", "decode" })]
    [InlineData("none", new[] { "denoise", "decode" })]
    [InlineData("0.6b", new[] { "score", "denoise", "decode" })]
    [InlineData("disabled", new[] { "denoise", "decode" })]
    [InlineData("DISABLED", new[] { "denoise", "decode" })]
    [InlineData("  ", new[] { "denoise", "decode" })]
    public void AceStepListsThePlannerOnlyWhenOneIsSelected(string? planner, string[] expected)
    {
        Assert.Equal(expected, MusicCatalog.Resolve("acestep").Stages(Request("acestep", new MusicRequest { Prompt = "la", LmModel = planner })).Select(s => s.Name));
    }

    [Theory]
    [InlineData("none", false)]
    [InlineData("disabled", false)]
    [InlineData("", false)]
    [InlineData("0.6b", true)]
    public void OnePlannerRuleServesTheValidatorAndTheStageTable(string model, bool selected)
    {
        Assert.Equal(selected, MusicRequestValidator.PlannerSelected(model));
        MusicRequest request = MusicRecipeRegistry.Resolve("acestep")!.Defaults.Apply(new MusicRequest { Prompt = "la", LmModel = model });
        Assert.Equal(selected, MusicCatalog.Resolve("acestep").Stages(request).Any(s => s.Name == "score"));
        Assert.Equal(selected, MusicRequestValidator.CheckInputs("musicgen", MusicRecipeRegistry.Resolve("musicgen")!.Constraints,
            new MusicRequest { Prompt = "la", LmModel = model }).Contains(nameof(MusicRequest.LmModel)));
    }

    [Fact]
    public void AColdRunStartsWithALoadingStage()
    {
        IReadOnlyList<(string Name, double Weight)> cold = MusicService.RunStages(MusicCatalog.Resolve("yue2"), Request(), resident: false);
        IReadOnlyList<(string Name, double Weight)> warm = MusicService.RunStages(MusicCatalog.Resolve("yue2"), Request(), resident: true);

        Assert.Equal("loading", cold[0].Name);
        Assert.Equal(warm.Count + 1, cold.Count);
        StagedProgressTests.AssertWellFormed(cold, StagedProgressTests.Play(cold, 1.0, knownTotal: true));
    }

    [Theory]
    [MemberData(nameof(Ids))]
    public void ALoadingStageHoldsATenthOfAColdRunWhateverTheFamilysWeightsSumTo(string id)
    {
        IReadOnlyList<(string Name, double Weight)> stages = MusicService.RunStages(MusicCatalog.Resolve(id), Request(id), resident: false);

        AssertLoadingIsATenth(stages);
        Assert.Equal(MusicCatalog.Resolve(id).Stages(Request(id)), MusicService.RunStages(MusicCatalog.Resolve(id), Request(id), resident: true));
    }

    [Fact]
    public void ALoadingStageHoldsATenthOfAColdScoreRun() => AssertLoadingIsATenth(MusicService.SymbolicStages(resident: false));

    private static void AssertLoadingIsATenth(IReadOnlyList<(string Name, double Weight)> stages)
    {
        Assert.Equal("loading", stages[0].Name);
        Assert.Equal(0.1, stages[0].Weight / stages.Sum(s => s.Weight), 9);

        // The first tick of the first real stage reports the end of loading, about a tenth, not nine tenths.
        StepPreview first = StageWeights.Weighted(stages, stages[1].Name, 0, 10, new StepPreview());
        Assert.Equal(0.1f, first.OverallFraction!.Value, 4);
        StepPreview end = StageWeights.Weighted(stages, "loading", 1, 1, new StepPreview());
        Assert.Equal(0.1f, end.OverallFraction!.Value, 4);
    }
}
