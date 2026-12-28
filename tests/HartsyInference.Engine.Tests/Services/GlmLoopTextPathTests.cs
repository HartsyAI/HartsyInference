using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Refusals for the opt-in GLM-5.4 route before the engine replaces a loaded model.</summary>
public sealed class GlmLoopTextPathTests
{
    private const long GiB = 1L << 30;

    [Fact]
    public void BothTheHostAndTheConfiguredLimitMustFitTheWorkingSet()
    {
        Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.Plan(null, 32 * GiB));
        Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.Plan(16 * GiB, null));
        Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.Plan(16 * GiB, 12 * GiB));
        Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.Plan(12 * GiB, 32 * GiB));
        ResidencyPlan plan = GlmLoopHostPlanner.Plan(16 * GiB, 32 * GiB);
        Assert.Equal(MemoryFitVerdict.Streamed, plan.Verdict);
        Assert.Equal(780_238_652_828, plan.MappedBytes);
        Assert.Equal(4 * GiB, plan.HeadroomBytes);
        Assert.Equal(16 * GiB, plan.AvailableBytes);
    }

    [Fact]
    public void AdmissionAllowsTheExactContextIncludingTheLastToken()
    {
        Assert.Null(GlmLoopHostPlanner.Refusal(448, 64));
        Assert.NotNull(GlmLoopHostPlanner.Refusal(449, 64));
        Assert.NotNull(GlmLoopHostPlanner.Refusal(20, int.MaxValue));
        Assert.Equal(513, GlmLoopHostPlanner.CacheRows);
    }

    [Fact]
    public async Task DisabledReferenceLeavesTheCurrentModelAlone()
    {
        string directory = Directory.CreateTempSubdirectory("glm-loop-refusal-").FullName;
        try
        {
            File.WriteAllText(Path.Combine(directory, "config.json"), """{"model_type":"glm_loop"}""");
            File.WriteAllText(Path.Combine(directory, "model.safetensors.index.json"), "{}");
            ModelSpec spec = new() { Requested = directory, Modality = Modality.Text, LocalPath = directory };
            TextRequest request = new()
            {
                Messages = [new TextMessage { Role = TextRole.User, Content = "Hi" }],
                Device = "cpu",
                MaxTokens = 1,
            };
            using InferenceEngine engine = new("cpu");
            TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("cpu");
            CpuBackend previous = new();
            slot.Backend = previous;
            slot.LoadedPath = "previous-model";

            HartsyInferenceException ex = await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, request));
            Assert.Contains(nameof(EngineOptions.Glm54StreamingBudgetBytes), ex.Message, StringComparison.Ordinal);
            Assert.Same(previous, slot.Backend);
            Assert.Equal("previous-model", slot.LoadedPath);
            Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.RequireRelease(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void RefuseImagesAndToolHistoryBeforeLoading()
    {
        TextMessage user = new() { Role = TextRole.User, Content = "Hi" };
        ImageData image = new() { Rgb = [0, 0, 0], Width = 1, Height = 1 };
        TextService.RequireGlmLoopRequest(new TextRequest { Messages = [user] });
        Assert.Throws<NotSupportedException>(() => TextService.RequireGlmLoopRequest(
            new TextRequest { Messages = [user with { Images = [image] }] }));
        Assert.Throws<NotSupportedException>(() => TextService.RequireGlmLoopRequest(
            new TextRequest { Messages = [user with { Role = TextRole.Tool }] }));
    }
}
