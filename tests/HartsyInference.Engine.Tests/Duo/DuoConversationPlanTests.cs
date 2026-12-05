using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>How <see cref="Services.DuoConversationService"/> reaches a Duo pipeline: through the video planner with the conversation marker, on the
/// tiny synthetic release.</summary>
public sealed class DuoConversationPlanTests : IDisposable
{
    private readonly DuoReleaseFixture _release = new();
    private readonly CpuBackend _cpu = new();

    public void Dispose()
    {
        _cpu.Dispose();
        _release.Dispose();
    }

    /// <summary>The service's planning path: a plan carrying the conversation marker and no run folder is bound and builds, where an unmarked one is
    /// refused for its missing folder; the Realization takes the release's shift when the plan leaves it unset, and refuses an off-grid step count
    /// when it opens, before anything loads on the device.</summary>
    [Fact]
    public async Task ConversationPlan_BuildsWithoutARunFolder()
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = "duo-v1-causal", Modality = Modality.Video, LocalPath = _release.Release };
        VideoRequest marked = new()
        {
            Prompt = "", Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size, Steps = DuoReleaseFixture.Steps, Frames = 17,
            Extra = new Dictionary<string, object> { [DuoRecipePipeline.ConversationKey] = "1" },
        };
        VideoPlan plan = await engine.VideoPlanning.PlanAsync(spec, marked);
        plan.ThrowIfInvalid();
        Assert.NotNull(plan.RequestBinding);
        using DuoRecipePipeline pipeline = new DuoRecipe().Build(
            new RecipeContext { CheckpointPath = _release.Release, Backend = _cpu, VideoPlan = plan },
            (_, _) => DuoReleaseFixture.Codecs(DuoReleaseFixture.ReferenceEncoder()));
        DuoRealizationOptions options = new()
        {
            Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size, Steps = plan.EffectiveSettings.Steps, Seed = 1, MaxBodyRows = 16,
            Portrait = new ImageData { Rgb = DuoReleaseFixture.Portrait(48, 80, 5), Width = 48, Height = 80 },
        };
        using (IDuoRealization realization = pipeline.OpenConversation(options))
        {
            Assert.Equal(-1, realization.NextBlock);
        }
        ArgumentException offGrid = Assert.Throws<ArgumentException>(() => pipeline.OpenConversation(options with { Steps = 3 }));
        Assert.Contains("the steps that fit are: 1, 2, 5, 25, 50", offGrid.Message, StringComparison.Ordinal);

        VideoPlan unmarked = await engine.VideoPlanning.PlanAsync(spec, marked with { Extra = new Dictionary<string, object>() });
        Assert.Contains("run folder", Assert.Throws<ArgumentException>(() => new DuoRecipe().Build(
            new RecipeContext { CheckpointPath = _release.Release, Backend = _cpu, VideoPlan = unmarked },
            (_, _) => DuoReleaseFixture.Codecs())).Message,
            StringComparison.Ordinal);
    }
}
