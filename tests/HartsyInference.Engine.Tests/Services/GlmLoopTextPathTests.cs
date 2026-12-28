using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Refusals for the opt-in GLM-5.4 route before the engine replaces a loaded model.</summary>
[Collection(HostMemoryCountersCollection.Name)]
public sealed class GlmLoopTextPathTests
{
    private const long GiB = 1L << 30;
    private const long WorkingSet = 11 * GiB + 106L * 513 * (512 + 64 + 128) * sizeof(float);

    [Fact]
    public void BothTheHostAndTheConfiguredLimitMustFitTheWorkingSet()
    {
        Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.Plan(null, 32 * GiB));
        Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.Plan(16 * GiB, null));
        Assert.Throws<OutOfHostMemoryException>(() => GlmLoopHostPlanner.Plan(16 * GiB, 12 * GiB));
        Assert.Throws<OutOfHostMemoryException>(() => GlmLoopHostPlanner.Plan(12 * GiB, 32 * GiB));
        ResidencyPlan plan = GlmLoopHostPlanner.Plan(16 * GiB, 32 * GiB);
        Assert.Equal(MemoryFitVerdict.Streamed, plan.Verdict);
        Assert.Equal(780_238_652_828, plan.MappedBytes);
        Assert.Equal(4 * GiB, plan.HeadroomBytes);
        Assert.Equal(16 * GiB, plan.AvailableBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StreamingCreditsOnlyLiveFoldedCopiesWithoutReducingThePolicyCost(bool cached)
    {
        const long large = 1L << 40;
        const long folded = 4 * GiB;
        long additional = WorkingSet - (cached ? folded : 0);
        HostMemoryReading Probe() => new(large, large, additional);
        StreamedTextMemory profile = GlmLoopHostPlanner.Memory(foldedBytes: folded);
        StreamedTextMemory.Admission admission = profile.Assess(large, new MemoryPolicy(), Probe, default, cached);
        Assert.Equal(MemoryFitVerdict.Streamed, admission.RequireFit().Verdict);
        Assert.Equal(WorkingSet, admission.Plan.WorkingSetBytes);
        Assert.Equal(additional, admission.Load.RequiredBytes);
        using (admission.Acquire(Probe, default))
            Assert.Equal((additional, additional), MemoryReservation.PendingHost());
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        StreamedTextMemory.Admission tight = profile.Assess(WorkingSet + 4 * GiB - 1, new MemoryPolicy(), Probe, default, cached);
        Assert.Equal(MemoryFitVerdict.Infeasible, tight.Plan.Verdict);
    }

    [Fact]
    public void AdmissionAllowsTheExactContextIncludingTheLastToken()
    {
        Assert.Null(GlmLoopHostPlanner.Refusal(448, 64));
        Assert.NotNull(GlmLoopHostPlanner.Refusal(449, 64));
        Assert.NotNull(GlmLoopHostPlanner.Refusal(20, int.MaxValue));
        Assert.Equal(513, GlmLoopHostPlanner.CacheRows);
        TextRequest exact = new()
        {
            Messages = [], RawTokenIds = new int[448], ForcedTokenIds = new int[64], MaxTokens = int.MaxValue, PrefixCacheCapacityHint = 513,
        };
        GlmLoopHostPlanner.Context.Validate(new MemoryPolicy(), exact);
    }

    [Fact]
    public async Task SystemPromptWithNoMessagesStillReservesTheDefaultReply()
    {
        using Fixture fixture = new();
        TextRequest request = new() { Messages = [], SystemPrompt = "hello", Device = "cpu" };
        NotSupportedException size = await fixture.Refusal<NotSupportedException>(request);
        Assert.Contains("4096 output tokens", size.Message);
        // A model-only forecast still checks the release layout without rendering a prompt.
        HartsyInferenceException pin = Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.RequireRelease(fixture.Model.LocalPath!));
        HartsyInferenceException preview = await Assert.ThrowsAsync<HartsyInferenceException>(() =>
            fixture.Engine.MemoryEstimation.AssessAsync(fixture.Model, new(1, 1)));
        Assert.Equal(pin.Message, preview.Message);
        fixture.AssertPreserved();
    }

    [Fact]
    public async Task AnExplicitBackendOrdinalCannotFallBackToCpu()
    {
        using Fixture fixture = new(device: "vulkan:1", backend: "vulkan:1");
        fixture.Engine.HostMemoryProbe = () => throw new InvalidOperationException("A pinned GPU reached CPU admission.");
        await fixture.Refusal<NotSupportedException>(fixture.Request with { Device = null });
    }

    [Fact]
    public async Task DisabledReferenceLeavesTheCurrentModelAlone()
    {
        using Fixture fixture = new(budget: null);
        HartsyInferenceException error = await fixture.Refusal<HartsyInferenceException>(fixture.Request);
        Assert.Contains(nameof(EngineOptions.Glm54StreamingBudgetBytes), error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ExactBudgetReachesReleaseCheckAndUnwindsTheClaim()
    {
        using Fixture fixture = new(WorkingSet + 4 * GiB);
        HartsyInferenceException pin = Assert.Throws<HartsyInferenceException>(() => GlmLoopHostPlanner.RequireRelease(fixture.Model.LocalPath!));
        HartsyInferenceException failure = await fixture.Refusal<HartsyInferenceException>(fixture.Request);
        Assert.Equal(pin.Message, failure.Message);
    }

    [Theory]
    [InlineData("gpu")]
    [InlineData("storage")]
    [InlineData("image")]
    [InlineData("video")]
    [InlineData("tools")]
    [InlineData("raw")]
    [InlineData("forced")]
    [InlineData("hint")]
    public async Task UnsupportedWorkFailsBeforeAdmission(string scenario)
    {
        using Fixture fixture = new(device: scenario == "gpu" ? "vulkan:0" : "cpu");
        fixture.Engine.HostMemoryProbe = () => throw new InvalidOperationException("Unsupported work reached host admission.");
        ImageData image = new() { Rgb = [0, 0, 0], Width = 1, Height = 1 };
        TextRequest request = fixture.Request;
        TextMessage user = request.Messages[0];
        await fixture.Refusal<NotSupportedException>(scenario switch
        {
            "gpu" => request,
            "storage" => request with { Memory = new MemoryPolicy { StorageOffload = "off" } },
            "image" => request with { Messages = [user with { Images = [image] }] },
            "video" => request with { Messages = [user with { VideoFrames = [new TimedImage { Image = image, TimestampSeconds = 0 }] }] },
            "tools" => request with { Tools = [new ToolDefinition { Name = "example" }] },
            "raw" => request with { Messages = [], RawTokenIds = new int[512] },
            "forced" => request with { Messages = [], RawTokenIds = [1], ForcedTokenIds = new int[512] },
            "hint" => request with { PrefixCacheCapacityHint = 514 },
            _ => throw new ArgumentOutOfRangeException(nameof(scenario)),
        });
    }

    [Theory]
    [InlineData("limit", MemoryFitVerdict.Infeasible)]
    [InlineData("commit", MemoryFitVerdict.Infeasible)]
    [InlineData("zero", MemoryFitVerdict.Infeasible)]
    [InlineData("unknown", MemoryFitVerdict.Unknown)]
    public async Task ForecastAndGenerationAgreeBeforeOpeningShards(string resource, MemoryFitVerdict verdict)
    {
        using Fixture fixture = new();
        long? free = resource switch { "unknown" => null, "zero" => 0, _ => WorkingSet + 4 * GiB };
        fixture.Engine.HostMemoryProbe = () => new HostMemoryReading(32 * GiB, free, resource == "commit" ? WorkingSet - 1 : WorkingSet);
        TextRequest request = fixture.Request with
        {
            Memory = resource == "limit" ? new MemoryPolicy { RamLimit = FormattableString.Invariant($"{WorkingSet + 4 * GiB - 1}") } : null,
        };
        MemoryFit fit = await fixture.Preview(request);
        Assert.Equal(verdict, fit.Verdict);
        Assert.Equal(WorkingSet, fit.Host!.Load!.RequiredBytes);
        Assert.Equal(WorkingSet, fit.Host.Load.CommitBytes);
        Assert.Equal(780_238_652_828, fit.Host.Estimate.MappedBytes);
        MemoryFit repeated = await fixture.Preview(request);
        Assert.Equal(fit.Host.Load, repeated.Host!.Load);
        Assert.Equal(fit.Reason, repeated.Reason);
        fixture.AssertPreserved();
        Exception failure = verdict == MemoryFitVerdict.Unknown
            ? await Assert.ThrowsAsync<NotSupportedException>(() => fixture.Engine.Text.GenerateAsync(fixture.Model, request))
            : await Assert.ThrowsAsync<OutOfHostMemoryException>(() => fixture.Engine.Text.GenerateAsync(fixture.Model, request));
        if (failure is OutOfHostMemoryException shortage)
        {
            Assert.False(shortage.BlockedByReservation);
            Assert.Equal(resource == "commit" ? WorkingSet : WorkingSet + 4 * GiB, shortage.RequiredBytes);
            Assert.Equal(resource == "zero" ? 0 : shortage.RequiredBytes - 1, shortage.AvailableBytes);
        }
        Assert.Contains(fit.Reason, failure.Message);
        fixture.AssertPreserved();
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

    private sealed class Fixture : IDisposable
    {
        private readonly string _directory = Directory.CreateTempSubdirectory("glm-loop-refusal-").FullName;
        private readonly CpuBackend _previous = new();
        private readonly TextDeviceSlot _slot;

        internal Fixture(long? budget = 16 * GiB, string device = "cpu", string backend = "cpu")
        {
            File.WriteAllText(Path.Combine(_directory, "config.json"), """{"model_type":"glm_loop"}""");
            File.WriteAllText(Path.Combine(_directory, "model.safetensors.index.json"), "{}");
            Model = new ModelSpec { Requested = _directory, Modality = Modality.Text, LocalPath = _directory };
            Request = new TextRequest { Messages = [new TextMessage { Role = TextRole.User, Content = "Hi" }], Device = device, MaxTokens = 1 };
            Engine = new InferenceEngine(backend, new EngineOptions { Glm54StreamingBudgetBytes = budget });
            Engine.HostMemoryProbe = () => new HostMemoryReading(32 * GiB, WorkingSet + 4 * GiB, WorkingSet);
            _slot = ((TextService)Engine.Text).EnsureSlot(device);
            _slot.Backend = _previous;
            _slot.LoadedPath = "previous-model";
        }

        internal InferenceEngine Engine { get; }
        internal ModelSpec Model { get; }
        internal TextRequest Request { get; }
        internal Task<MemoryFit> Preview(TextRequest request) => Engine.MemoryEstimation.AssessAsync(Model, new(1, 1) { Text = request });

        internal async Task<T> Refusal<T>(TextRequest request) where T : Exception
        {
            T preview = await Assert.ThrowsAsync<T>(() => Preview(request));
            AssertPreserved();
            T load = await Assert.ThrowsAsync<T>(() => Engine.Text.GenerateAsync(Model, request));
            Assert.Equal(preview.Message, load.Message);
            AssertPreserved();
            return load;
        }

        internal void AssertPreserved()
        {
            Assert.Same(_previous, _slot.Backend);
            Assert.Equal("previous-model", _slot.LoadedPath);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }

        public void Dispose()
        {
            Engine.Dispose();
            Directory.Delete(_directory, recursive: true);
        }
    }
}
