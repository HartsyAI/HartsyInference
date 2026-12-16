using System.Diagnostics;
using System.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The pause a text unload's last collection adds (TextService.CollectReleased): an aggressive, compacting collection against a plain
/// one, with another loaded model's managed weights live (Qwen4-35B-A3B's 164 hyper-connection arrays of 8 MB) and the unloaded model's as
/// garbage. Run it with the host's collector (<c>DOTNET_gcServer=1</c> for an ASP.NET Core host such as SwarmUI); it reports, it asserts
/// nothing about speed.</summary>
[Trait("Category", "Slow")]
[Collection(HostMemoryCountersCollection.Name)]
public sealed class UnloadCollectionPauseBenchmark(ITestOutputHelper output)
{
    private const int Arrays = 164;
    private const int ArrayFloats = 2_097_152;
    private const int Rounds = 5;

    [Fact]
    public void AggressiveAgainstPlain_WithAnotherModelLive()
    {
        List<float[]> live = Allocate();
        List<double> aggressive = [], plain = [];
        for (int round = 0; round < Rounds; round++)
        {
            aggressive.Add(Pause(aggressive: true));
            plain.Add(Pause(aggressive: false));
        }
        GC.KeepAlive(live);
        output.WriteLine($"server GC {GCSettings.IsServerGC}; {Arrays} x {ArrayFloats * 4L >> 20} MB live and the same dead per round");
        output.WriteLine($"aggressive ms: {string.Join(", ", aggressive.Select(static m => m.ToString("F0")))}");
        output.WriteLine($"plain ms: {string.Join(", ", plain.Select(static m => m.ToString("F0")))}");
        Assert.All(aggressive.Concat(plain), static ms => Assert.True(double.IsFinite(ms)));
    }

    private static double Pause(bool aggressive)
    {
        List<float[]>? dead = Allocate();
        dead = null;
        GC.KeepAlive(dead);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long started = Stopwatch.GetTimestamp();
        if (aggressive) GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);
        else GC.Collect();
        return Stopwatch.GetElapsedTime(started).TotalMilliseconds;
    }

    private static List<float[]> Allocate()
    {
        List<float[]> arrays = new(Arrays);
        for (int i = 0; i < Arrays; i++)
        {
            float[] a = new float[ArrayFloats];
            a[^1] = i;
            arrays.Add(a);
        }
        return arrays;
    }
}
