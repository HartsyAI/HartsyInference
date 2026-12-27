using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class SingleDeviceTextRoutingTests
{
    private static readonly TextRequest Plain = new() { Messages = [], Placement = "auto" };

    [Fact]
    public void AutoLoopedGpuCanUseCpuAdmissionWhenTheGpuCannotEnforceALimit()
    {
        using NanbeigeCpuMemoryTests.Fixture fixture = new();
        string path = fixture.Path;
        MemoryPolicy server = new() { Devices = ["cuda:2"] };
        using InferenceEngine engine = new("auto", new EngineOptions { Memory = server });
        TextService service = (TextService)engine.Text;
        MemoryPolicy limited = new() { RamLimit = "8GiB" };
        TextRequest request = Plain with { Memory = limited, RawTokenIds = [1, 2, 3], MaxTokens = 8 };
        foreach (bool preview in new[] { true, false })
        {
            TextRequest resolved = service.ResolveAuto(path, request, preview);
            Assert.Equal("cpu", resolved.Device);
            Assert.Equal(8L << 30, resolved.Memory!.RamLimitBytes);
            TextPlacementCandidate gpu = Assert.Single(resolved.AutoCandidates);
            Assert.Equal("cuda:2", gpu.DeviceKey);
            Assert.False(gpu.Feasible);
            Assert.Contains("cannot be verified", gpu.Reason);
            Assert.Equal(gpu.Reason, resolved.AutoFallbackReason);
            TextRequest constrained = service.ResolveAuto(path, request with { Memory = limited with { RamLimit = "1MiB" } }, preview);
            TextPlacement plan = TextService.PlanPlacement("cpu", path, constrained);
            Assert.False(plan.Feasible);
            Assert.Contains("RAM limit", plan.Reason);
            Assert.Contains(gpu.Reason, plan.Reason);
            Assert.Equal("cuda:2", service.ResolveAuto(path, Plain, preview).Device);
            Assert.Equal("cuda:2", service.ResolveAuto(path, request with { Device = "cuda:2" }, preview).Device);
            Assert.Equal("cuda:2", service.ResolveAuto(path, request with { Placement = "gpu" }, preview).Device);
            Assert.Equal("cuda:2", service.ResolveAuto(path, request with { Memory = limited with { CpuFallback = "off" } }, preview).Device);
            Assert.Equal("cuda:2", service.ResolveAuto(path, request with { Memory = limited with { CpuCompute = "off" } }, preview).Device);
        }
    }

    [Theory]
    [InlineData("cuda", null, "cuda:2")]
    [InlineData("cuda:0", null, "cuda:0")]
    [InlineData("cuda", "cuda:0", "cuda:0")]
    [InlineData("cuda", "cuda:3", "cuda:3")]
    [InlineData("cpu", "cuda:4", "cuda:4")]
    [InlineData("cuda", "cpu", "cpu")]
    public void MossVlResolvesTheSameSlotBeforePreviewAndLoad(string engineSelector, string? requested, string expected)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory("hartsy-single-moss-");
        try
        {
            string path = Path.Combine(root.FullName, "model.gguf");
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", "moss_vl");
                writer.Flush();
            }
            File.WriteAllText(Path.Combine(root.FullName, "config.json"), """{"model_type":"moss_vl"}""");
            File.WriteAllBytes(Path.Combine(root.FullName, "model.safetensors"), []);
            using InferenceEngine engine = new(engineSelector, new EngineOptions
            {
                Placement = new PlacementConfig { ShardDevices = ["cuda:2", "cuda:3"] },
            });
            TextService service = (TextService)engine.Text;
            Assert.True(TextService.SingleDeviceOnly("moss_vl"));
            foreach (string checkpoint in new[] { path, root.FullName })
            {
                TextRequest input = Plain with { Device = requested };
                TextRequest preview = service.ResolveAuto(checkpoint, input, preview: true);
                TextRequest load = service.ResolveAuto(checkpoint, input, preview: false);
                Assert.Equal(expected, service.NormalizeDeviceKey(preview.Device));
                Assert.Equal(expected, service.NormalizeDeviceKey(load.Device));
                string[] stages = service.ResolveShardDevices(expected);
                List<int> probes = [];
                string? Probe(int ordinal)
                {
                    probes.Add(ordinal);
                    return null;
                }
                if (checkpoint == path)
                    Assert.NotNull(GgufRouteAdmission.ValidateCurrent(path, "moss_vl", expected, stages, 1, load, cudaRefusal: Probe));
                else
                    Assert.False(HfTextDirectoryLoader.ValidateDirectoryPolicy(HfCheckpointDirectory.TryProbe(checkpoint)!,
                        new MemoryPolicy(), expected, load.Placement, stages, Probe));
                if (expected == "cpu") Assert.Empty(probes);
                else Assert.Equal([BackendFactory.ParseOrdinal(expected)], probes);
            }
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData("moss_vl")]
    [InlineData("deepseek_vl_v2")]
    [InlineData("lfm3")]
    [InlineData("spark2_5")]
    public void ExplicitDirectoryRanksDoNotCollapseToOneDevice(string type)
    {
        HfCheckpointInfo info = new("fixture", "config.json", null, null, type, null);
        string[] stages = ["cuda:1", "cuda:2"];
        bool Check(string device, int degree = 1, bool allow = true) =>
            HfTextDirectoryLoader.ValidateDirectoryPolicy(info, new MemoryPolicy { AllowFallback = allow },
                device, "auto", stages, _ => throw new InvalidOperationException("Unexpected CUDA probe."), degree);
        Assert.Throws<NotSupportedException>(() => Check("cuda:1+cuda:2"));
        Assert.Throws<NotSupportedException>(() => Check("cuda:1", degree: 2));
        Assert.Throws<NotSupportedException>(() => Check("cuda:1", allow: false));
        Assert.Throws<ArgumentException>(() => Check("cpu"));
    }

    [Fact]
    public void MossVlGuardsEngineStagesBeforeAnyCudaProbe()
    {
        string[] stages = ["cuda:1", "cuda:2"];
        string? Check(string device, MemoryPolicy policy, int degree = 1) =>
            GgufRouteAdmission.ValidateCurrent("fixture.gguf", "moss_vl", device, stages, degree,
                Plain with { Memory = policy }, cudaRefusal: _ => throw new InvalidOperationException("Unexpected CUDA probe."));
        Assert.Throws<ArgumentException>(() => Check("cpu", new()));
        Assert.Throws<ArgumentException>(() => Check("cuda:0", new() { Devices = ["cuda:0", "cuda:1"] }));
        Assert.Throws<NotSupportedException>(() => Check("cuda:0", new() { AllowFallback = false }));
        Assert.Throws<NotSupportedException>(() => Check("cuda:0", new(), degree: 2));
    }

    [Fact]
    public void ReplacingASplitGatesThePinnedSlotAndRetiringStages()
    {
        using InferenceEngine engine = new("cuda:0", new EngineOptions
        {
            Placement = new PlacementConfig { ShardDevices = ["cuda:2", "cuda:3"] },
        });
        TextService service = (TextService)engine.Text;
        TextDeviceSlot slot = new()
        {
            LoadedPath = "previous.gguf",
            PlannedPlacement = new TextPlacement(TextPlacementMode.Split, true, ["cuda:2", "cuda:3"], 0, 10, 20, "previous"),
        };
        Assert.Equal([0, 2, 3], service.LoadGateOrdinalsFor(slot, "cuda:0", "moss-directory", null).Distinct().OrderBy(i => i));
    }

    [Fact]
    public void FailedSplitGatesParkedBackendsEvenAfterClearingItsPlan()
    {
        using InferenceEngine engine = new("cuda:0");
        TextService service = (TextService)engine.Text;
        using IBackend last = DispatchProxy.Create<IBackend, HostBackend>();
        using IBackend stage = DispatchProxy.Create<IBackend, HostBackend>();
        ((HostBackend)last).Device = DeviceKind.Cuda(2);
        ((HostBackend)stage).Device = DeviceKind.Cuda(1);
        TextDeviceSlot slot = new() { Backend = last, ExtraStageBackends = [stage] };
        Assert.Equal([0, 1, 2], service.LoadGateOrdinalsFor(slot, "cuda:0", "moss-directory", null).Distinct().OrderBy(i => i));
        slot.ExtraStageBackends = null;
        Assert.Equal([0, 2], service.LoadGateOrdinalsFor(slot, "cuda:0", "moss-directory", null).Distinct().OrderBy(i => i));
    }

    [Fact]
    public async Task CancelledRealtimeOpenDoesNotCreateASlot()
    {
        using InferenceEngine engine = new("cpu");
        TextService service = (TextService)engine.Text;
        ModelSpec spec = new() { Requested = "fixture", Modality = Modality.Text, LocalPath = "fixture.gguf" };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            service.OpenRealtimeAsync(spec, new RealtimeVlmRequest { Device = "cpu" }, new CancellationToken(canceled: true)));
        Assert.Null(service.SlotFor("cpu"));
    }

    [Fact]
    public async Task CancellationDuringRealtimeLoadReleasesTheSlotBeforeStartingASession()
    {
        using InferenceEngine engine = new("cpu");
        TextService service = (TextService)engine.Text;
        using CancellationTokenSource cancel = new();
        using IBackend backend = DispatchProxy.Create<IBackend, HostBackend>();
        ((HostBackend)backend).OnDeviceRead = cancel.Cancel;
        using IHostReferenceTextModel model = DispatchProxy.Create<IHostReferenceTextModel, HostBackend>();
        ModelSpec spec = new() { Requested = "fixture", Modality = Modality.Text, LocalPath = "fixture.gguf" };
        TextDeviceSlot slot = service.EnsureSlot("cpu");
        slot.Backend = backend;
        slot.HostReference = model;
        slot.LoadedPath = spec.LocalPath;
        try
        {
            // Warm backend validation runs inside LoadInto, after the slot lock has been acquired.
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
                service.OpenRealtimeAsync(spec, new RealtimeVlmRequest { Device = "cpu" }, cancel.Token));
            Assert.Equal(1, slot.Lock.CurrentCount);
            Assert.Same(model, slot.HostReference);
        }
        finally
        {
            slot.Backend = null;
            slot.HostReference = null;
            slot.LoadedPath = null;
        }
    }

    [Fact]
    public void SingleDeviceReuseRetiresAHostBackendLeftInAGpuSlot()
    {
        IBackend backend = DispatchProxy.Create<IBackend, HostBackend>();
        TextDeviceSlot slot = new() { Backend = backend };
        TextService.RetireMismatchedBackend(slot, "cpu");
        Assert.Same(backend, slot.Backend);
        TextService.RetireMismatchedBackend(slot, "cuda:0");
        Assert.Null(slot.Backend);
        Assert.True(((HostBackend)backend).Disposed);
    }

    public class HostBackend : DispatchProxy
    {
        public bool Disposed { get; private set; }
        public DeviceKind Device { get; set; } = DeviceKind.Cpu;
        public Action? OnDeviceRead { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == "get_Device")
            {
                OnDeviceRead?.Invoke();
                return Device;
            }
            if (targetMethod?.Name != "Dispose") throw new NotSupportedException(targetMethod?.Name);
            Disposed = true;
            return null;
        }
    }
}
