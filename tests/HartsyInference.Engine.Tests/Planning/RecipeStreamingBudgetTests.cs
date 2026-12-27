using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using Xunit;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>A physically roomy card can keep more blocks than a caller's explicit VRAM budget allows.</summary>
public sealed class RecipeStreamingBudgetTests
{
    private static readonly MemoryEstimate Estimate = new()
    {
        FamilyId = "streaming-budget-probe",
        Accuracy = MemoryEstimateAccuracy.Recipe,
        Phases = [new MemoryPhase(MemoryComponent.Denoiser, 80, 10, 30, Streamable: true)],
    };

    private static readonly VramPolicy Policy = VramPolicy.For(VramTier.Auto);

    [Theory]
    [InlineData("50", null)]
    [InlineData(null, "50")]
    public void PreviewAndAdmissionRejectABudgetOnlyTheMinimumWindowCanMeet(string? limit, string? reserve)
    {
        MemoryPolicy memory = new() { VramLimit = limit, VramReserve = reserve };
        HostMemoryDevice device = new(true, 50, static _ => true, Policy, false);
        HostMemoryFit host = new()
        {
            Estimate = new HostMemoryEstimate { Declared = true, OwnedBytes = 0, MappedBytes = 0, Parts = [] },
            Verdict = HostMemoryVerdict.Fits,
            Reason = "ample",
        };
        using IBackend gpu = DispatchProxy.Create<IBackend, TestDevice>();
        Assert.Equal(MemoryFitVerdict.Streamed,
            MemoryFitJudge.Judge(Estimate, Policy, true, 50, 50, static _ => true).Verdict);
        NotSupportedException preview = Assert.Throws<NotSupportedException>(() => RecipeMemoryAdmission.Preview(
            new HostMemoryReading(100, 100, 100), device, gpu, memory, true, host, Estimate, true, 100));
        NotSupportedException admission = Assert.Throws<NotSupportedException>(() =>
            RecipeMemoryAdmission.DeviceClaimBytes(Estimate, Policy, memory, true, 50));
        Assert.Equal(preview.Message, admission.Message);
        Assert.Contains("resident blocks", admission.Message);
        Assert.Equal(100L, MemoryReservation.Available(gpu.DeviceKey, 100));
    }

    [Fact]
    public void AutomaticStreamingKeepsItsFloorButExplicitCapsRequireRoomForTheFullPeak()
    {
        Assert.Equal(40L, RecipeMemoryAdmission.DeviceClaimBytes(Estimate, Policy, new MemoryPolicy(), true, 50));
        Assert.Equal(90L, RecipeMemoryAdmission.DeviceClaimBytes(Estimate, Policy, new MemoryPolicy { VramLimit = "90" }, true, 90));
        Assert.Throws<OutOfVramException>(() =>
            RecipeMemoryAdmission.DeviceClaimBytes(Estimate, Policy, new MemoryPolicy { VramLimit = "39" }, true, 39));
        Assert.Throws<OutOfVramException>(() =>
            RecipeMemoryAdmission.DeviceClaimBytes(Estimate, Policy, new MemoryPolicy { VramLimit = "50" }, false, 50));
    }

    public class TestDevice : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_Device" => DeviceKind.Cuda(61028),
            "get_DeviceKey" => "cuda:61028",
            "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }
}
