using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Diffusion.Pipelines.MovieRoll;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The per-op profile windows of a MovieRoll run: with <c>diagnostics.profile</c> on, the backend's profile is reset at the start of sampling and written at its
/// end (<c>sampling</c>), then again around the decode (<c>decode</c>); with it off, no backend call is made.</summary>
[Collection(MovieRollGenerateCollection.Name)]
public sealed class MovieRollProfileWindowTests
{
    public class Recorder : DispatchProxy
    {
        internal List<string> Calls { get; } = [];

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "Sync":
                case "ResetOpProfile":
                    Calls.Add(targetMethod.Name);
                    break;
                case "DumpOpProfile":
                    Calls.Add($"DumpOpProfile:{args![0]}");
                    break;
            }
            return null;
        }
    }

    [Fact]
    public void WithTheProfileOnEachWindowIsSyncedResetBodyThenSyncedAndDumpedUnderItsLabel()
    {
        try
        {
            KnobStore.Set(EngineKnobs.Profile, true);
            IBackend backend = DispatchProxy.Create<IBackend, Recorder>();
            Recorder recorder = (Recorder)(object)backend;
            List<string> order = recorder.Calls;

            int sampled = MovieRollPipeline.Profiled(backend, "sampling", () => { order.Add("body"); return 7; });
            string decoded = MovieRollPipeline.Profiled(backend, "decode", () => { order.Add("body"); return "frames"; });

            Assert.Equal(7, sampled);
            Assert.Equal("frames", decoded);
            Assert.Equal(["Sync", "ResetOpProfile", "body", "Sync", "DumpOpProfile:sampling", "Sync", "ResetOpProfile", "body", "Sync", "DumpOpProfile:decode"], order);
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }

    [Fact]
    public void WithTheProfileOffTheBodyRunsAloneAndTheBackendIsNotCalled()
    {
        KnobStore.ResetOverrides();
        IBackend backend = DispatchProxy.Create<IBackend, Recorder>();
        Recorder recorder = (Recorder)(object)backend;

        int result = MovieRollPipeline.Profiled(backend, "sampling", () => 3);

        Assert.Equal(3, result);
        Assert.Empty(recorder.Calls);
    }

    [Fact]
    public void ABodyThatThrowsStillWritesItsWindow()
    {
        try
        {
            KnobStore.Set(EngineKnobs.Profile, true);
            IBackend backend = DispatchProxy.Create<IBackend, Recorder>();
            Recorder recorder = (Recorder)(object)backend;

            Assert.Throws<InvalidOperationException>(() => MovieRollPipeline.Profiled<int>(backend, "sampling", () => throw new InvalidOperationException("x")));

            Assert.Equal(["Sync", "ResetOpProfile", "Sync", "DumpOpProfile:sampling"], recorder.Calls);
        }
        finally
        {
            KnobStore.ResetOverrides();
        }
    }
}
