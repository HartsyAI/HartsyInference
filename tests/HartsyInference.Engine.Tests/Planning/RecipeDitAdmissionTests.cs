using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class RecipeDitAdmissionTests
{
    private const long GiB = 1L << 30;

    [Fact]
    public void BothPreviewAndRuntimeClampWindowsFreeBytesBeforeChoosingACut()
    {
        DitStageDevice runtime = RecipeDitAdmission.Snapshot("cuda:61856", 20 * GiB, 24 * GiB, 10 * GiB);
        DitStageDevice preview = RecipeDitAdmission.Snapshot("cuda:61856", 10 * GiB, 24 * GiB, 10 * GiB);
        Assert.Equal(runtime, preview);
        Assert.Equal(10 * GiB, runtime.RawFreeBytes);
    }

    [Fact]
    public void PreviewReadsEachCardOnceAndRefusesTheStageThatExceedsItsPhysicalRoom()
    {
        DitStageProfile profile = new(0, Enumerable.Repeat(GiB, 6).ToArray());
        int calls = 0;
        DitStageDevice Read(string key)
        {
            calls++;
            return RecipeDitAdmission.Snapshot(key, 12 * GiB, 24 * GiB, key == "cuda:61852" ? GiB : 10 * GiB);
        }
        DitStagePlan plan = RecipeDitAdmission.Project(profile, ["cuda:61851", "cuda:61852", "cuda:61851"], Read);
        Assert.Equal(2, calls);
        MemoryFit fit = RecipeDitAdmission.WithStages(new MemoryFit
        {
            Verdict = MemoryFitVerdict.Resident, Reason = "pooled", EffectiveTier = VramTier.Auto,
        }, plan);
        Assert.Same(plan, fit.DitPlan);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Contains("cuda:61852", fit.Reason);
        DitStagePlan unmeasured = profile.Plan([Read("cuda:61851"), Read("cuda:61853")]);
        Assert.Equal(MemoryFitVerdict.Unknown,
            RecipeDitAdmission.WithStages(fit with { Verdict = MemoryFitVerdict.Resident }, unmeasured).Verdict);
    }

    [Fact]
    public void UploadRechecksFreeMemoryAndRollsBackAllDevicesTogether()
    {
        using IBackend first = StageDevice.Create(61854);
        using IBackend second = StageDevice.Create(61855);
        DitStageProfile profile = new(0, [GiB, GiB, GiB, GiB]);
        DitStagePlan plan = Assert.IsType<DitStagePlan>(RecipeDitAdmission.Prepare(profile, first, [second]));
        using (RecipeDitAdmission.ReservePreload(plan, first, [second]))
        {
            Assert.Equal(2 * GiB, MemoryReservation.Available(first.DeviceKey, 4 * GiB));
            Assert.Equal(2 * GiB, MemoryReservation.Available(second.DeviceKey, 4 * GiB));
        }
        ((StageDevice)second).Free = PlacementPlanner.PerDeviceReserveBytes + 2 * GiB - 1;
        OutOfVramException refusal = Assert.Throws<OutOfVramException>(() =>
            RecipeDitAdmission.ReservePreload(plan, first, [second]));
        Assert.Contains(second.DeviceKey, refusal.Message);
        Assert.Equal(4 * GiB, MemoryReservation.Available(first.DeviceKey, 4 * GiB));
        Assert.Equal(4 * GiB, MemoryReservation.Available(second.DeviceKey, 4 * GiB));
    }

    public class StageDevice : DispatchProxy
    {
        private int _ordinal;
        internal long Free { get; set; } = 8 * GiB;

        internal static IBackend Create(int ordinal)
        {
            IBackend backend = DispatchProxy.Create<IBackend, StageDevice>();
            ((StageDevice)backend)._ordinal = ordinal;
            return backend;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Cuda(_ordinal),
            "get_DeviceKey" => $"cuda:{_ordinal}",
            "GetVramInfo" => (Free, 10 * GiB),
            "TrimMemoryPool" or "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }
}
