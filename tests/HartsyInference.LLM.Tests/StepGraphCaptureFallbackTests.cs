using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>Answers a backend's CaptureGraph: each call throws <see cref="Fault"/> (an invalidated capture), returns <see cref="Handle"/>,
/// or declines with null when neither is set. Every other member goes to the real backend (see <see cref="Over"/>).</summary>
public class CaptureStandIn : DispatchProxy
{
    public int Calls { get; private set; }
    public Exception? Fault { get; set; }
    public object? Handle { get; set; }

    /// <summary>A backend that forwards everything to <paramref name="target"/> except CaptureGraph, which this stand-in answers.</summary>
    public static (IBackend Backend, CaptureStandIn Capture) Over(IBackend target)
    {
        IBackend interceptor = DispatchProxy.Create<IBackend, CaptureStandIn>();
        IBackend backend = ForwardingBackend.Create(target, intercept: interceptor,
            intercepted: new HashSet<string>(StringComparer.Ordinal) { nameof(IBackend.CaptureGraph) });
        return (backend, (CaptureStandIn)(object)interceptor);
    }

    protected override object? Invoke(MethodInfo? method, object?[]? args)
    {
        if (method?.Name != nameof(IBackend.CaptureGraph))
            throw new NotSupportedException($"The capture stand-in answers only CaptureGraph, not {method?.Name}.");
        Calls++;
        if (Fault is not null) throw Fault;
        return Handle;
    }
}

public sealed class StepGraphCaptureFallbackTests
{
    private static readonly Action NoWork = () => { };

    [Fact]
    public void AnInvalidatedCapture_ReturnsNull_AndTheBudgetStopsTheRetries()
    {
        using CpuBackend cpu = new();
        (IBackend backend, CaptureStandIn capture) = CaptureStandIn.Over(cpu);
        capture.Fault = new InvalidOperationException("CUDA error 901: CUDA_ERROR_STREAM_CAPTURE_INVALIDATED (simulated)");
        StepGraphFailureBudget budget = new();

        for (int attempt = 0; attempt < 5; attempt++)
            Assert.Null(StepGraphCapture.TryCapture(backend, NoWork, budget, "test"));

        Assert.Equal(StepGraphFailureBudget.MaxFailures, capture.Calls);
        Assert.True(budget.Exhausted);
    }

    [Fact]
    public void ADeclinedCapture_CountsAsAFailure()
    {
        using CpuBackend cpu = new();
        (IBackend backend, CaptureStandIn capture) = CaptureStandIn.Over(cpu);
        StepGraphFailureBudget budget = new();

        Assert.Null(StepGraphCapture.TryCapture(backend, NoWork, budget, "test"));

        Assert.Equal(1, capture.Calls);
        Assert.False(budget.Exhausted);
    }

    [Fact]
    public void ASuccessfulCapture_ReturnsItsHandle_AndLeavesTheBudgetAlone()
    {
        using CpuBackend cpu = new();
        (IBackend backend, CaptureStandIn capture) = CaptureStandIn.Over(cpu);
        object handle = new();
        capture.Handle = handle;
        StepGraphFailureBudget budget = new();

        Assert.Same(handle, StepGraphCapture.TryCapture(backend, NoWork, budget, "test"));

        Assert.False(budget.Exhausted);
    }

    [Fact]
    public void AnOutOfMemoryCapture_Propagates_AndIsNotCountedAgainstTheBudget()
    {
        using CpuBackend cpu = new();
        (IBackend backend, CaptureStandIn capture) = CaptureStandIn.Over(cpu);
        capture.Fault = new OutOfMemoryException("simulated");
        StepGraphFailureBudget budget = new();

        Assert.Throws<OutOfMemoryException>(() => StepGraphCapture.TryCapture(backend, NoWork, budget, "test"));

        Assert.False(budget.Exhausted);
    }

    [Fact]
    public void DeviceOutOfMemory_IsTheVramFailure_AloneOrInAnAggregate_AndNotTheHostOne()
    {
        Assert.True(StepGraphCapture.IsDeviceOutOfMemory(new OutOfVramException(1024, 0)));
        Assert.True(StepGraphCapture.IsDeviceOutOfMemory(new AggregateException(new InvalidOperationException(), new OutOfVramException(1024, 0))));
        Assert.False(StepGraphCapture.IsDeviceOutOfMemory(new OutOfMemoryException("simulated")));
        Assert.False(StepGraphCapture.IsDeviceOutOfMemory(new InvalidOperationException("capture invalidated")));
    }

    [Fact]
    public void AnOutOfMemoryBackoff_CountsNoFailure_DoublesUpToItsCap_AndShortensAfterACapture()
    {
        StepGraphFailureBudget budget = new();
        Assert.False(budget.TakeBackoffStep());

        int expected = StepGraphFailureBudget.InitialBackoffSteps;
        for (int run = 0; run < 12; run++)
        {
            Assert.Equal(expected, budget.RecordOutOfMemory());
            for (int step = 0; step < expected; step++) Assert.True(budget.TakeBackoffStep(), $"back-off {run} ended at step {step}");
            Assert.False(budget.TakeBackoffStep());
            expected = Math.Min(expected * 2, StepGraphFailureBudget.MaxBackoffSteps);
        }
        Assert.False(budget.Exhausted);

        budget.RecordCaptured();
        Assert.Equal(StepGraphFailureBudget.InitialBackoffSteps, budget.RecordOutOfMemory());
    }

    // A capture that runs out of device memory (alone or inside an aggregate, as an aborted capture reports it) is not a refusal and does not
    // fail the request: the step runs eagerly (null), no failure is counted, and the next captures are skipped for the back-off.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADeviceOutOfMemoryCapture_RunsEagerly_CountsNoFailure_AndBacksOff(bool aggregate)
    {
        using CpuBackend cpu = new();
        (IBackend backend, CaptureStandIn capture) = CaptureStandIn.Over(cpu);
        OutOfVramException vram = new(1024, 0);
        capture.Fault = aggregate ? new AggregateException("end capture failed", vram) : vram;
        StepGraphFailureBudget budget = new();

        Assert.Null(StepGraphCapture.TryCapture(backend, NoWork, budget, "test"));
        Assert.Equal(1, capture.Calls);
        Assert.False(budget.Exhausted);

        capture.Fault = null;
        capture.Handle = new object();
        for (int step = 0; step < StepGraphFailureBudget.InitialBackoffSteps; step++)
            Assert.Null(StepGraphCapture.TryCapture(backend, NoWork, budget, "test"));
        Assert.Equal(1, capture.Calls);
        Assert.Same(capture.Handle, StepGraphCapture.TryCapture(backend, NoWork, budget, "test"));
        Assert.Equal(2, capture.Calls);
    }
}
