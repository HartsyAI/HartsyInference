using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class CpuReplacementTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public async Task CpuAutoOmitsOnlyProjectionCopiesWhenTheFusedLoadExceedsTheCap(bool granite, bool allFloat)
    {
        using IDisposable knobs = KnobProfile.Create("cpu-projections").With(EngineKnobs.ContinuousBatching, false)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using Fixture fixture = new(false, allFloat, granite: granite);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = fixture.Path, LocalPath = fixture.Path, Modality = Modality.Text };
        TextRequest work = new()
        {
            Messages = [], RawTokenIds = [65, 66], ForcedTokenIds = [67], MaxTokens = 1,
            Memory = new MemoryPolicy { Retention = "keep", RamReserve = "0", RamLimit = "32MiB" },
        };
        Task<MemoryFit> Preview(TextRequest request) => engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request });
        TextRequest Capped(long bytes) => work with
        {
            Memory = work.Memory! with { RamLimit = bytes.ToString(CultureInfo.InvariantCulture) },
        };

        MemoryFit generous = await Preview(work);
        Assert.Equal(MemoryFitVerdict.Resident, generous.Verdict);
        TextPlacement fused = generous.Placement!;
        Assert.False(fused.SkipProjectionFusion);
        Assert.DoesNotContain("slower", generous.Reason, StringComparison.OrdinalIgnoreCase);
        CpuTransformerProfile profile = fused.CpuTransformer!.Value;
        long copies = (32 + 16 + 16 + (granite ? 0 : 2 * 64)) * 32 * sizeof(float);
        Assert.Equal(copies, profile.ProjectionCopyBytes);
        TextResult baseline = await engine.Text.GenerateAsync(spec, work);
        AssertLoadedWeights(engine, fused);
        Assert.True(engine.Text.Unload());

        long minimum = fused.HostRequiredBytes!.Value - copies;
        TextRequest tight = Capped(minimum);
        TextRequest shortByOne = Capped(minimum - 1);
        async Task AssertBlocked()
        {
            MemoryFit refused = await Preview(shortByOne);
            Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
            Assert.Contains("RAM limit", refused.Reason);
            Assert.Contains("Raise it by 1 B", refused.Reason);
            HartsyInferenceException error = await Assert.ThrowsAsync<HartsyInferenceException>(
                () => engine.Text.GenerateAsync(spec, shortByOne));
            Assert.Contains("Raise it by 1 B", error.Message);
        }

        await AssertBlocked();
        Assert.Empty(engine.Text.LoadedPlacements);
        MemoryFit exact = await Preview(tight);
        TextPlacement separate = exact.Placement!;
        Assert.True(separate.Feasible, exact.Reason);
        Assert.True(separate.SkipProjectionFusion);
        Assert.Equal(copies, separate.ProjectionCopyBytesAvoided);
        Assert.Contains("slower", exact.Reason, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("projection", exact.Reason, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(minimum, separate.HostRequiredBytes);
        Assert.Equal(fused.CommitBytes - copies, separate.CommitBytes);
        Assert.Equal(fused.ContextTokens, separate.ContextTokens);
        CpuTransformerProfile compact = separate.CpuTransformer!.Value;
        Assert.Equal(0, compact.ProjectionCopyBytes);
        Assert.Equal(profile.Execution - copies, compact.Execution);
        Assert.Equal(profile.Mapped, compact.Mapped);
        // An otherwise eligible continuous batching server must keep the reduced plan on
        // the fixed pipeline. No additional paged KV pool was part of the admission.
        using IDisposable batching = KnobProfile.Create("compact-scheduler")
            .With(EngineKnobs.ContinuousBatching, true).With(EngineKnobs.AllowDownloads, false).Push();
        TextResult result = await engine.Text.GenerateAsync(spec, tight);
        TextDeviceSlot compactSlot = ((TextService)engine.Text).SlotFor("cpu")!;
        Assert.Null(compactSlot.Scheduler);
        Assert.Null(compactSlot.SchedulerPool);
        Assert.Equal(2, result.PromptTokens);
        Assert.Equal(1, result.CompletionTokens);
        Assert.Equal(Assert.Single(baseline.TokenScores!), Assert.Single(result.TokenScores!));
        GgufLanguageModel model = AssertLoadedWeights(engine, separate);

        MemoryFit warm = await Preview(tight);
        Assert.True(warm.Placement!.Feasible, warm.Reason);
        Assert.True(warm.Placement.SkipProjectionFusion);
        Assert.Contains("slower", warm.Reason, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(minimum - profile.Mapped - compact.Execution, warm.Placement.HostRequiredBytes);
        await AssertBlocked();
        Assert.Same(model, AssertLoadedWeights(engine, separate));
        TextResult reused = await engine.Text.GenerateAsync(spec, tight);
        Assert.Equal(Assert.Single(result.TokenScores!), Assert.Single(reused.TokenScores!));
        Assert.Same(model, AssertLoadedWeights(engine, separate));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task FailedSchedulerReportsNoCapacityUntilGenerationOrRedeployRecoversIt(bool redeploy)
    {
        using IDisposable knobs = KnobProfile.Create("cpu-scheduler-fault").With(EngineKnobs.ContinuousBatching, true)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using Fixture fixture = new(false, true, checkpointOnly: true);
        using InferenceEngine engine = new("cpu", new EngineOptions { KvPageSize = 16, KvPoolBytesBudget = 16 * 1024 });
        ModelSpec spec = new() { Requested = "tiny", LocalPath = fixture.Path, Modality = Modality.Text };
        DeploymentRequest deployment = new() { DeploymentId = "worker", Model = spec };
        TextService service = (TextService)engine.Text;
        Assert.Equal(DeploymentState.Ready, (await service.DeployAsync(deployment)).State);
        TextRequest work = new() { Messages = [], RawTokenIds = [65, 66], MaxTokens = 3, Temperature = 0 };
        TextResult before = await service.GenerateAsync(spec, work);
        TextDeviceSlot slot = service.SlotFor("cpu")!;
        DynamicBatchScheduler failed = Assert.IsType<DynamicBatchScheduler>(slot.Scheduler);
        PagedKvPool oldPool = Assert.IsType<PagedKvPool>(slot.SchedulerPool);
        failed.BeforeRemoveHeadForTests = () => throw new InvalidOperationException("injected admission loop failure");
        await Assert.ThrowsAsync<SchedulerStoppedException>(() => service.GenerateAsync(spec, work).WaitAsync(TimeSpan.FromSeconds(10)));
        Assert.True(SpinWait.SpinUntil(() => !failed.IsLoopAlive, TimeSpan.FromSeconds(10)));

        DeploymentCapacity unavailable = new(DeploymentState.Degraded, 0, 0, 0, null, null);
        Assert.Equal(unavailable, service.Capacity(deployment.DeploymentId));
        DeploymentStatus status = Assert.Single(service.Deployments);
        Assert.Equal(DeploymentState.Degraded, status.State);
        Assert.Contains("scheduler", status.Problem);
        if (redeploy)
            Assert.Equal(DeploymentState.Ready, (await service.DeployAsync(deployment)).State);

        TextResult after = await service.GenerateAsync(spec, work).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(before.Text, after.Text);
        Assert.Equal(before.CompletionTokens, after.CompletionTokens);
        Assert.NotSame(failed, slot.Scheduler);
        Assert.True(slot.Scheduler!.IsLoopAlive);
        Assert.Throws<ObjectDisposedException>(() => oldPool.AllocatePage());
        Assert.Equal(DeploymentState.Ready, Assert.Single(service.Deployments).State);
        Assert.Null(Assert.Single(service.Deployments).Problem);
        DeploymentCapacity recovered = service.Capacity(deployment.DeploymentId)!;
        Assert.Equal(DeploymentState.Ready, recovered.State);
        Assert.True(recovered.MaxConcurrent > 0);
        Assert.Equal(oldPool.MaxPages, recovered.KvPagesFree);
        Assert.Equal(DeploymentUnloadOutcome.Unloaded, service.UnloadDeployment(deployment.DeploymentId));
    }

    [Fact]
    public async Task StoppingSchedulerKeepsTheEntireSlotUntilItsLoopHasExited()
    {
        using IDisposable knobs = KnobProfile.Create("cpu-drain").With(EngineKnobs.ContinuousBatching, true)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using Fixture fixture = new(false, true);
        using InferenceEngine engine = new("cpu", new EngineOptions { KvPageSize = 16, KvPoolBytesBudget = 16 * 1024 });
        ModelSpec spec = new() { Requested = fixture.Path, LocalPath = fixture.Path, Modality = Modality.Text };
        TextRequest work = new() { Messages = [], RawTokenIds = [65, 66], MaxTokens = 1, Temperature = 0 };
        await engine.Text.GenerateAsync(spec, work);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        DynamicBatchScheduler scheduler = Assert.IsType<DynamicBatchScheduler>(slot.Scheduler);
        GgufLanguageModel model = Assert.IsType<GgufLanguageModel>(slot.Model);
        IBackend backend = Assert.IsAssignableFrom<IBackend>(slot.Backend);
        PagedKvPool pool = Assert.IsType<PagedKvPool>(slot.SchedulerPool);

        // Hold the loop after the request has become cancellable. Once the queue fails, no
        // caller holds a lease but a repeated Dispose still returns before the loop exits.
        TaskCompletionSource paused = new(TaskCreationOptions.RunContinuationsAsynchronously);
        using ManualResetEventSlim resume = new();
        scheduler.BeforeRemoveHeadForTests = () =>
        {
            paused.TrySetResult();
            if (!resume.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException();
        };
        Task queued = scheduler.SubmitAsync(new() { RawTokenIds = [65, 66], MaxTokens = 1 }, null, default);
        Task stop = Task.CompletedTask;
        try
        {
            await paused.Task.WaitAsync(TimeSpan.FromSeconds(10));
            stop = Task.Run(scheduler.Dispose);
            await Assert.ThrowsAsync<SchedulerStoppedException>(() => queued.WaitAsync(TimeSpan.FromSeconds(10)));
            Assert.False(slot.HasLeases);
            Assert.True(scheduler.IsLoopAlive);
            Assert.False(engine.Text.Unload());
            MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = work });
            Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
            Assert.Contains("scheduler is stopping", preview.Reason);
            MemoryPolicy allowed = new() { Devices = ["cuda:0", "cuda:1"] };
            TextService service = (TextService)engine.Text;
            Assert.Equal([0, 1], service.LoadGateOrdinalsFor(slot, "cuda:0", fixture.Path, allowed).Order());
            HartsyInferenceException busy = await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, work));
            Assert.Contains("scheduler is stopping", busy.Message);
            Assert.Same(model, slot.Model);
            Assert.Same(backend, slot.Backend);
            Assert.Same(scheduler, slot.Scheduler);
            Assert.Same(pool, slot.SchedulerPool);
        }
        finally
        {
            resume.Set();
            await stop;
        }
        Assert.True(SpinWait.SpinUntil(() => !scheduler.IsLoopAlive, TimeSpan.FromSeconds(10)));
        await engine.Text.GenerateAsync(spec, work);
        Assert.NotSame(scheduler, slot.Scheduler);
        Assert.NotSame(model, slot.Model);
        Assert.True(engine.Text.Unload());
    }

    [Fact]
    public async Task OnlyAnAdmittedSchedulerRequestCanKeepTheWarmModel()
    {
        using IDisposable knobs = KnobProfile.Create("cpu-scheduled-retention").With(EngineKnobs.ContinuousBatching, true)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using Fixture fixture = new(false, true);
        using InferenceEngine engine = new("cpu", new EngineOptions { KvPageSize = 16, KvPoolBytesBudget = 16 * 1024 });
        ModelSpec spec = new() { Requested = fixture.Path, LocalPath = fixture.Path, Modality = Modality.Text };
        TextRequest work = new() { Messages = [], RawTokenIds = [65, 66], MaxTokens = 1, Temperature = 0 };
        await engine.Text.GenerateAsync(spec, work);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        DynamicBatchScheduler scheduler = Assert.IsType<DynamicBatchScheduler>(slot.Scheduler);
        Assert.False(slot.KeepUntilUnload);

        TextRequest keep = work with { Memory = new MemoryPolicy { Retention = "keep" } };
        scheduler.CancelQueued();
        try
        {
            await Assert.ThrowsAsync<SchedulerStoppedException>(() => engine.Text.GenerateAsync(spec, keep));
            Assert.False(slot.HasLeases);
            Assert.False(slot.KeepUntilUnload);
        }
        finally
        {
            scheduler.ResumeAdmission();
        }

        // A submission that reaches the queue can still fail admission to the eight-page pool.
        ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(
            () => engine.Text.GenerateAsync(spec, keep with { MaxTokens = 160 }));
        Assert.Contains("KV pages", error.Message);
        Assert.False(slot.HasLeases);
        Assert.False(slot.KeepUntilUnload);

        await engine.Text.GenerateAsync(spec, keep);
        Assert.Same(scheduler, slot.Scheduler);
        Assert.False(slot.HasLeases);
        Assert.True(slot.KeepUntilUnload);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task TighterCapCanReloadOnlyAnIdleUnpinnedCpuModel(bool keep, bool pinOnReuse)
    {
        using IDisposable knobs = KnobProfile.Create("cpu-reload").With(EngineKnobs.ContinuousBatching, false)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using Fixture fixture = new(false, false);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = fixture.Path, LocalPath = fixture.Path, Modality = Modality.Text };
        TextRequest work = new()
        {
            Messages = [], RawTokenIds = [65, 66], ForcedTokenIds = [67], MaxTokens = 1,
            Memory = new MemoryPolicy { Retention = keep && !pinOnReuse ? "keep" : null, RamReserve = "0", RamLimit = "32MiB" },
        };
        Task<MemoryFit> Preview(TextRequest request) => engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = request });
        TextResult baseline = await engine.Text.GenerateAsync(spec, work);
        TextPlacement fused = Assert.Single(engine.Text.LoadedPlacements).Placement;
        GgufLanguageModel original = AssertLoadedWeights(engine, fused);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Assert.Equal(keep && !pinOnReuse, slot.KeepUntilUnload);
        if (pinOnReuse)
        {
            await engine.Text.GenerateAsync(spec, work with { Memory = work.Memory! with { Retention = "keep" } });
            Assert.Same(original, AssertLoadedWeights(engine, fused));
            Assert.True(slot.KeepUntilUnload);
        }
        // Preview and execution must agree about reuse even if a later request spells the same path differently.
        spec = spec with { LocalPath = Path.Combine(Path.GetDirectoryName(fixture.Path)!, ".", Path.GetFileName(fixture.Path)) };
        CpuTransformerProfile profile = fused.CpuTransformer!.Value;
        long minimum = fused.HostRequiredBytes!.Value - profile.ProjectionCopyBytes;
        TextRequest Capped(long bytes, string? retention = null) => work with
        {
            Memory = work.Memory! with { Retention = retention, RamLimit = bytes.ToString(CultureInfo.InvariantCulture) },
        };

        TextRequest shortByOne = Capped(minimum - 1);
        MemoryFit refused = await Preview(shortByOne);
        Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
        Assert.Contains("Raise it by 1 B", refused.Reason);
        await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, shortByOne));
        Assert.Same(original, AssertLoadedWeights(engine, fused));

        TextRequest pinned = Capped(minimum, "keep");
        Assert.Contains("explicit unload", (await Preview(pinned)).Reason);
        await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, pinned));
        Assert.Same(original, AssertLoadedWeights(engine, fused));

        Assert.Equal(keep, slot.KeepUntilUnload);
        TextRequest tight = Capped(minimum);
        MemoryFit exact = await Preview(tight);
        Assert.Same(original, AssertLoadedWeights(engine, fused));
        if (keep)
        {
            Assert.Equal(MemoryFitVerdict.Infeasible, exact.Verdict);
            Assert.Contains("explicit unload", exact.Reason);
            await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, tight));
            Assert.Same(original, AssertLoadedWeights(engine, fused));
            return;
        }
        TextPlacement separate = exact.Placement!;
        Assert.True(separate.Feasible, exact.Reason);
        Assert.True(separate.SkipProjectionFusion);
        Assert.Equal(profile.Execution, separate.ReplaceableHostBytes);
        Assert.Equal(minimum, separate.HostRequiredBytes);
        TextResult result = await engine.Text.GenerateAsync(spec, tight);
        Assert.Equal(Assert.Single(baseline.TokenScores!), Assert.Single(result.TokenScores!));
        Assert.NotSame(original, AssertLoadedWeights(engine, separate));
        Assert.Equal(0, Assert.Single(engine.Text.LoadedPlacements).Placement.ReplaceableHostBytes);
    }

    [Fact]
    public async Task ToolsWithoutMessagesUseTheRenderedPromptBeforeCpuReplacement()
    {
        using IDisposable knobs = KnobProfile.Create("cpu-tools").With(EngineKnobs.ContinuousBatching, false)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using Fixture fixture = new(false, false, tools: true);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = fixture.Path, LocalPath = fixture.Path, Modality = Modality.Text };
        TextRequest request = new()
        {
            Messages = [], ForcedTokenIds = [67], MaxTokens = 1,
            Tools = [new ToolDefinition { Name = "lookup", Description = new string('x', 97) }],
            Memory = new MemoryPolicy { RamReserve = "0", RamLimit = "32MiB" },
        };
        Task<MemoryFit> Preview(TextRequest work) => engine.MemoryEstimation.AssessAsync(spec, new(1, 1) { Text = work });
        MemoryFit cold = await Preview(request);
        Assert.True(cold.Placement!.Feasible, cold.Reason);
        Assert.False(cold.Placement.AssumedContext);
        Assert.Equal(97, cold.Placement.PromptTokens);
        TextResult result = await engine.Text.GenerateAsync(spec, request);
        Assert.Equal(97, result.PromptTokens);
        Assert.Equal(result.PromptTokens, (await Preview(request)).Placement!.PromptTokens);
        GgufLanguageModel model = AssertLoadedWeights(engine, cold.Placement);

        // Only the tool schema changes. Neither forecast may replace the old weights to try a default context.
        TextRequest larger = request with
        {
            Tools = [new ToolDefinition { Name = "lookup", Description = new string('x', 9000) }],
            Memory = request.Memory! with { RamLimit = cold.Placement.HostRequiredBytes!.Value.ToString(CultureInfo.InvariantCulture) },
        };
        MemoryFit refused = await Preview(larger);
        Assert.Equal(9000, refused.Placement!.PromptTokens);
        Assert.Equal(MemoryFitVerdict.Infeasible, refused.Verdict);
        await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(spec, larger));
        Assert.Same(model, AssertLoadedWeights(engine, cold.Placement));
    }

    private static GgufLanguageModel AssertLoadedWeights(InferenceEngine engine, TextPlacement expected)
    {
        TextPlacement actual = Assert.Single(engine.Text.LoadedPlacements).Placement;
        Assert.Equal(TextPlacementMode.Cpu, actual.Mode);
        Assert.Equal(expected.SkipProjectionFusion, actual.SkipProjectionFusion);
        Assert.Equal(expected.ProjectionCopyBytesAvoided, actual.ProjectionCopyBytesAvoided);
        Assert.Equal(expected.HostRequiredBytes, actual.HostRequiredBytes);
        Assert.Equal(expected.CommitBytes, actual.CommitBytes);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Assert.True(slot.Lock.Wait(0));
        try
        {
            // Tied embeddings and all converted expert stacks are visible to the idle-slot ownership walk.
            Assert.Equal(expected.CpuTransformer!.Value.Execution, TextService.ReplaceableCpuWeights(slot, "other.gguf"));
            return slot.Model!;
        }
        finally
        {
            slot.Lock.Release();
        }
    }

    [Theory]
    [InlineData(".gguf", false)]
    [InlineData(".bin", false)]
    [InlineData(".gguf", true)]
    public async Task ModelSwitchUsesConditionalCreditOnlyUntilThePreviousLoadIsReleased(string extension, bool granite)
    {
        using IDisposable knobs = KnobProfile.Create("cpu-switch").With(EngineKnobs.ContinuousBatching, false)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using Fixture first = new(false, false, extension, granite);
        using Fixture second = new(true, true);
        using InferenceEngine engine = new("cpu");
        TextRequest work = new()
        {
            Messages = [], RawTokenIds = [1], ForcedTokenIds = [2], MaxTokens = 1,
            Memory = new MemoryPolicy { Retention = "keep", RamReserve = "0", RamLimit = "32MiB" },
        };
        ModelSpec Spec(string path) => new() { Requested = path, LocalPath = path, Modality = Modality.Text };
        await engine.Text.GenerateAsync(Spec(first.Path), work);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Tensor original = slot.Model!.Transformer.EmbeddingTable!;
        StackedExperts.CpuStack[] stacks = [.. slot.Model.CpuExpertStacks];
        Assert.Equal(granite ? 3 : 0, stacks.Length);
        Read(original);
        ModelSpec target = Spec(second.Path);
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(target, new(1, 1) { Text = work });
        Assert.Equal(slot.PlannedPlacement!.CpuTransformer!.Value.Execution, preview.Placement!.ReplaceableHostBytes);
        Assert.Equal(0, preview.Placement.ReplaceableDeviceBytes);
        TextRequest capped = work with { Memory = work.Memory! with { RamLimit = "1" } };
        MemoryFit blocked = await engine.MemoryEstimation.AssessAsync(target, new(1, 1) { Text = capped });
        Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Verdict);
        await Assert.ThrowsAsync<HartsyInference.Core.Exceptions.HartsyInferenceException>(() =>
            engine.Text.GenerateAsync(target, capped));
        Assert.Equal(first.Path, slot.LoadedPath);
        Read(original);
        foreach (StackedExperts.CpuStack stack in stacks) Read(stack.Source);
        await engine.Text.GenerateAsync(target, work);
        Assert.Throws<ObjectDisposedException>(() => Read(original));
        foreach (StackedExperts.CpuStack stack in stacks) AssertReleased(stack);
        LoadedModelPlacement loaded = Assert.Single(engine.Text.LoadedPlacements);
        Assert.Equal(second.Path, loaded.ModelPath);
        Assert.Equal(0, loaded.Placement.ReplaceableHostBytes);
        Assert.Equal(preview.Placement.HostRequiredBytes, loaded.Placement.HostRequiredBytes);
        Assert.True(engine.Text.Unload());
        Assert.Empty(engine.Text.LoadedPlacements);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GraniteCreditsOnlyPrivateConvertedStacksOnceAndInvalidatesTheirViews(bool mapped)
    {
        using Fixture fixture = new(false, mapped, granite: true);
        TextDeviceSlot slot = fixture.Slot;
        StackedExperts.CpuStack[] stacks = [.. slot.Model!.CpuExpertStacks];
        Tensor[] views = [.. slot.Model.Transformer.EnumerateExpertWeights()];
        Assert.Equal(9, views.Length);
        Assert.All(views, view => Assert.Equal(mapped, MappedTensorReads.IsMappedView(view)));
        Assert.Equal(mapped ? 0 : 3, stacks.Length);
        const long qkv = (32 + 16 + 16) * 32 * sizeof(float);
        const long direct = (257 + 32) * 32 * sizeof(float) + 2 * qkv;
        const long experts = 3 * 3 * 64 * 32 * sizeof(float);
        long expected = mapped ? qkv : direct + experts;
        Assert.Equal(expected, TextService.ReplaceableCpuWeights(slot, "other.gguf"));
        slot.VisionPath = "mmproj.gguf";
        Assert.Equal(0, TextService.ReplaceableCpuWeights(slot, "other.gguf"));
        slot.Pipeline = null;
        TextService.ReleaseCpuWeights(slot);
        foreach (Tensor view in views) Read(view);
        slot.VisionPath = null;
        TextService.ReleaseCpuWeights(slot);
        TextService.ReleaseCpuWeights(slot);
        if (mapped)
        {
            foreach (Tensor view in views) Read(view);
        }
        else
        {
            foreach (StackedExperts.CpuStack stack in stacks) AssertReleased(stack);
            foreach (Tensor view in views) Assert.Throws<ObjectDisposedException>(() => Read(view));
        }
    }

    [Fact]
    public void BorrowedExpertStackDoesNotTransferItsBackingAllocation()
    {
        using Fixture fixture = new(false, true, granite: true);
        using Tensor external = new(new TensorShape(3 * 64, 32), DType.F32);
        using Tensor borrowed = external.Reshape(new TensorShape(32, 64, 3));
        Dictionary<string, Tensor> weights = new() { ["model.layers.0.mlp.up_exps.weight"] = borrowed };
        List<StackedExperts.CpuStack> converted = [];
        GgufLanguageModel.SplitStackedExperts(weights, fixture.Slot.Model!.Config, converted);
        Assert.Empty(converted);
        Assert.Equal(3, weights.Count);
        foreach (Tensor view in weights.Values) view.Dispose();
        Read(external);
    }

    private static void AssertReleased(StackedExperts.CpuStack stack)
    {
        Assert.Throws<ObjectDisposedException>(() => Read(stack.Source));
        Assert.Throws<ObjectDisposedException>(() => Read(stack.Flat));
        Assert.All(stack.Views, view => Assert.Throws<ObjectDisposedException>(() => Read(view)));
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void OnlyCreditedOwnersAreExplicitlyReleased(bool separateHead, bool allFloat)
    {
        using Fixture fixture = new(separateHead, allFloat);
        TextDeviceSlot slot = fixture.Slot;
        GgufLanguageModel model = slot.Model!;
        Tensor table = model.Transformer.EmbeddingTable!;
        Tensor[] weights = [.. model.Transformer.EnumerateWeights()];
        const long fusion = (32 + 16 + 16 + 2 * 64) * 32 * sizeof(float);
        const long originals = fusion + (32 + 64 + 257) * 32 * sizeof(float);
        long expected = allFloat ? fusion : fusion + originals;
        Assert.Equal(expected + (separateHead && !allFloat ? table.ElementCount * sizeof(float) : 0),
            slot.PlannedPlacement!.CpuTransformer!.Value.Execution);
        Assert.Equal(expected, TextService.ReplaceableCpuWeights(slot, "other.gguf"));
        Assert.Equal(0, TextService.ReplaceableCpuWeights(slot, fixture.Path));
        Assert.Equal(0, TextService.ReplaceableCpuWeights(slot, ""));

        // Nothing is released while the pipeline can still run. Final release must work even
        // though this test keeps strong references to the model, tokenizer and every weight.
        TextService.ReleaseCpuWeights(slot);
        Assert.Equal(expected, TextService.ReplaceableCpuWeights(slot, "other.gguf"));
        slot.Pipeline = null;
        TextService.ReleaseCpuWeights(slot);
        foreach (Tensor tensor in weights)
        {
            if (tensor.OwnsMemory) Assert.Throws<ObjectDisposedException>(() => Read(tensor));
            else Read(tensor);
        }
        if (separateHead) Read(table);
        else Assert.Throws<ObjectDisposedException>(() => Read(table));
        Assert.Equal(257, model.Config.VocabSize);
        Assert.NotEmpty(model.Tokenizer.EncodeOrdinary("hi"));
    }

    [Fact]
    public void RequiresExclusiveIdleCpuSlotWithSupportedLoad()
    {
        using Fixture fixture = new(separateHead: false, allFloat: false);
        TextDeviceSlot slot = fixture.Slot;
        long Credit() => TextService.ReplaceableCpuWeights(slot, "other.gguf");
        Assert.True(Credit() > 0);
        slot.Lock.Release();
        Assert.Equal(0, Credit());
        slot.Lock.Wait();
        TextPlacement load = slot.PlannedPlacement!;
        slot.PlannedPlacement = load with { CpuTransformer = null };
        Assert.Equal(0, Credit());
        slot.PlannedPlacement = load;
        slot.ExtraStageBackends = [];
        Assert.Equal(0, Credit());
        slot.ExtraStageBackends = null;
        using PagedKvPool pool = new(1, 2, 8, 16, 1);
        slot.SchedulerPool = pool;
        Assert.Equal(0, Credit());
        slot.SchedulerPool = null;
        slot.EnterLease();
        try
        {
            Assert.Equal(0, Credit());
            TextGenerationPipeline pipeline = slot.Pipeline!;
            slot.Pipeline = null;
            TextService.ReleaseCpuWeights(slot);
            slot.Pipeline = pipeline;
        }
        finally
        {
            slot.ExitLease();
        }
        Assert.True(Credit() > 0);
    }

    private static float Read(Tensor tensor) => tensor.AsReadOnlySpan<float>()[0];

    /// <summary>One real CPU GGUF load, including tokenizer, optional output and both layer fusions.</summary>
    internal sealed class Fixture : IDisposable
    {
        public string Path { get; }
        public TextDeviceSlot Slot { get; } = new();

        public Fixture(bool separateHead, bool allFloat, string extension = ".gguf", bool granite = false, bool tools = false,
            bool checkpointOnly = false, bool omitTokenizer = false)
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"hartsy-{Guid.NewGuid():N}{extension}");
            Slot.Lock.Wait();
            try
            {
                using (GgufWriter writer = new(Path))
                {
                    string arch = granite ? "granitemoe" : "llama";
                    writer.SetMetadata("general.architecture", arch);
                    writer.SetMetadata($"{arch}.block_count", 1u);
                    writer.SetMetadata($"{arch}.embedding_length", 32u);
                    writer.SetMetadata($"{arch}.attention.head_count", 4u);
                    writer.SetMetadata($"{arch}.attention.head_count_kv", 2u);
                    writer.SetMetadata($"{arch}.feed_forward_length", 64u);
                    writer.SetMetadata($"{arch}.vocab_size", 257u);
                    if (granite)
                    {
                        writer.SetMetadata($"{arch}.expert_count", 3u);
                        writer.SetMetadata($"{arch}.expert_used_count", 2u);
                    }
                    string[] tokens = new string[257];
                    for (int i = 0; i < 256; i++) tokens[i] = ByteLevelCodec.EncodeBytes([(byte)i]);
                    tokens[256] = "hi";
                    if (tools)
                        writer.SetMetadata("tokenizer.chat_template", "{% for tool in tools %}{{ tool.function.description }}{% endfor %}");
                    writer.SetMetadata("tokenizer.ggml.model", "gpt2");
                    if (!omitTokenizer) writer.SetMetadata("tokenizer.ggml.tokens", tokens);
                    writer.SetMetadata("tokenizer.ggml.merges", new[] { "h i" });
                    void Add(string key, DType type, params long[] shape)
                    {
                        TensorShape dims = new(shape);
                        DType stored = allFloat ? DType.F32 : type;
                        writer.AddTensor(key, dims, stored, () => new Tensor(dims, stored));
                    }
                    Add("token_embd.weight", DType.Q8_0, 257, 32);
                    if (separateHead) Add("output.weight", DType.F16, 257, 32);
                    Add("output_norm.weight", DType.F32, 32);
                    Add("blk.0.attn_norm.weight", DType.F32, 32);
                    Add("blk.0.ffn_norm.weight", DType.F32, 32);
                    Add("blk.0.attn_q.weight", DType.Q8_0, 32, 32);
                    Add("blk.0.attn_k.weight", DType.F16, 16, 32);
                    Add("blk.0.attn_v.weight", DType.BF16, 16, 32);
                    Add("blk.0.attn_output.weight", DType.Q8_0, 32, 32);
                    if (granite)
                    {
                        Add("blk.0.ffn_gate_inp.weight", DType.F32, 3, 32);
                        Add("blk.0.ffn_gate_exps.weight", DType.Q8_0, 3, 64, 32);
                        Add("blk.0.ffn_up_exps.weight", DType.F16, 3, 64, 32);
                        Add("blk.0.ffn_down_exps.weight", DType.Q4_0, 3, 32, 64);
                    }
                    else
                    {
                        Add("blk.0.ffn_gate.weight", DType.Q8_0, 64, 32);
                        Add("blk.0.ffn_up.weight", DType.F16, 64, 32);
                        Add("blk.0.ffn_down.weight", DType.Q8_0, 32, 64);
                    }
                    writer.Flush();
                }
                if (checkpointOnly) return;
                using GgufLoader probe = new();
                probe.Load(Path);
                Slot.PlannedPlacement = new TextPlacement(TextPlacementMode.Cpu, true, ["cpu"], 0, 0, 0, "")
                {
                    CpuTransformer = CpuTransformerProfile.Read(probe),
                };
                Slot.Backend = new CpuBackend();
                Slot.Model = GgufLanguageModel.LoadCore(Path, lowVramQuant: false, dequantizeToF32: true,
                    keepQuantized: null, trackCpuExpertStacks: granite);
                Slot.Pipeline = new TextGenerationPipeline(Slot.Model.Transformer, Slot.Model.Tokenizer, Slot.Backend, Slot.Model.Template);
                Slot.LoadedPath = Path;
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            if (Slot.Model is { } model)
            {
                Slot.Pipeline = null;
                TextService.ReleaseCpuWeights(Slot);
                if (!model.Config.TieWordEmbeddings) model.Transformer.EmbeddingTable?.Dispose();
                model.Dispose();
            }
            Slot.Backend?.Dispose();
            Slot.Lock.Dispose();
            File.Delete(Path);
        }
    }
}
