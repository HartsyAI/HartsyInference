using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary><see cref="TextEncoderTensorHelpers.MakeResidentCopy"/> owns the host tensor it is handed: it releases it exactly once
/// whether the copy succeeds or faults. Before the fix the resident output was created before the try whose finally releases the
/// host, so a fault on that creation left the host behind.</summary>
/// <remarks>Non-parallel: the tensor probe is a process-wide seam.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class TextEncoderTensorHelpersFaultTests
{
    /// <summary>Tensor events of one clean copy: the resident output's creation and its materialization in the backend copy.</summary>
    private const int CopyEvents = 2;

    /// <summary>A clean copy makes the same two events as before the fix, returns the host's values and releases the host once.</summary>
    [Fact]
    public void ACleanResidentCopyReleasesTheHostOnceAndReturnsTheCopy()
    {
        using CpuBackend backend = new();
        bool armed = false;
        int copyEvents = 0;
        using TensorFaultProbe probe = new()
        {
            FailWhen = (_, _) =>
            {
                if (armed) copyEvents++;
                return false;
            },
        };
        Tensor host = Host();
        armed = true;
        using Tensor resident = TextEncoderTensorHelpers.MakeResidentCopy(backend, host);
        armed = false;
        List<string> leaks = probe.Leaks(resident);
        Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
        Assert.Equal(CopyEvents, copyEvents);
        Assert.Equal(host.Shape, resident.Shape);
        Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f], resident.AsSpan<float>().ToArray());
    }

    /// <summary>A fault at every event of the copy raises that fault, releases the host exactly once and leaves no tensor.</summary>
    [Fact]
    public void AFaultAtEveryEventOfAResidentCopyReleasesTheHostOnceAndLeavesNoTensor()
    {
        using CpuBackend backend = new();
        List<string> failures = [];
        for (int n = 1; n <= CopyEvents; n++)
        {
            bool armed = false;
            int copyEvents = 0;
            int failAt = n;
            using TensorFaultProbe probe = new() { FailWhen = (_, _) => armed && ++copyEvents == failAt };
            Tensor host = Host();
            armed = true;
            Exception? error = Record.Exception(() => TextEncoderTensorHelpers.MakeResidentCopy(backend, host));
            armed = false;
            if (error is not InjectedTensorFault)
            {
                failures.Add($"event {n}: {(error is null ? "no exception" : error.GetType().Name + ": " + error.Message)}");
            }
            failures.AddRange(probe.Leaks().Select(leak => $"event {n}: {leak}"));
        }
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private static Tensor Host()
    {
        Tensor host = new(new TensorShape(2, 3), DType.F32);
        float[] values = [1f, 2f, 3f, 4f, 5f, 6f];
        values.CopyTo(host.AsSpan<float>());
        return host;
    }
}
