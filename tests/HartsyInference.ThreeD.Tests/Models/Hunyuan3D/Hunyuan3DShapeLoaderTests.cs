using System.Diagnostics;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ThreeD.Pipelines;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Models.Hunyuan3D;

// NativeBuffer and MmapHandle counters are process-wide.
[CollectionDefinition(nameof(Hunyuan3DHostCounters), DisableParallelization = true)]
public sealed class Hunyuan3DHostCounters;

/// <summary>Load a local Hunyuan3D-2 checkpoint twice on CPU, optionally with the separate FlashVDM decoder.</summary>
[Collection(nameof(Hunyuan3DHostCounters))]
[Trait("Category", "Integration")]
public sealed class Hunyuan3DShapeLoaderTests(ITestOutputHelper output)
{
    [RealWeightsFact("HARTSY_HY3D_SHAPE")]
    public void CpuLoaderMatchesHeaderProfileAndReleasesEveryWeightAcrossTwoCycles()
    {
        string path = Environment.GetEnvironmentVariable("HARTSY_HY3D_SHAPE")!;
        string? flashVae = Environment.GetEnvironmentVariable("HARTSY_HY3D_FLASH_VAE");
        if (string.IsNullOrWhiteSpace(flashVae)) flashVae = null;
        using CpuBackend backend = new();
        // Drain earlier tests' finalizers before measuring. Neither cycle forces a collection.
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long nativeBefore = NativeBuffer.LiveBytes;
        long mappedBefore = MmapHandle.LiveMappedBytes;
        Hunyuan3DHostProfile profile = Assert.IsType<Hunyuan3DHostProfile>(Hunyuan3DHostProfile.Read(path, flashVae));
        Assert.Equal(mappedBefore, MmapHandle.LiveMappedBytes);
        Assert.Equal(nativeBefore, NativeBuffer.LiveBytes);
        output.WriteLine($"Forecast mapped={profile.MappedBytes} owned={profile.OwnedBytes} flashVdm={flashVae is not null}");

        for (int cycle = 1; cycle <= 2; cycle++)
        {
            Stopwatch timer = Stopwatch.StartNew();
            Hunyuan3DShapePipeline pipeline = Hunyuan3DShapePipeline.LoadFromPath(backend, path, flashVdmVaeDir: flashVae);
            Tensor[] retained;
            using (pipeline)
            {
                long loadMs = timer.ElapsedMilliseconds;
                retained = pipeline.OwnedWeights().ToArray();
                long owned = retained.Sum(weight => weight.OwnedHostBytes);
                long native = NativeBuffer.LiveBytes - nativeBefore;
                long mapped = MmapHandle.LiveMappedBytes - mappedBefore;
                output.WriteLine($"Cycle {cycle} loadMs={loadMs} tensors={retained.Length} mapped={mapped} owned={owned} native={native}");
                Assert.NotEmpty(retained);
                Assert.Distinct(retained, ReferenceEqualityComparer.Instance);
                Assert.All(retained, weight =>
                {
                    Assert.Equal(DType.F32, weight.DType);
                    Assert.Equal(weight.Shape.ElementCount * sizeof(float), weight.OwnedHostBytes);
                });
                Assert.Equal(profile.MappedBytes, mapped);
                Assert.Equal(profile.OwnedBytes, owned);
                Assert.Equal(owned, native);
                timer.Restart();
            }
            output.WriteLine($"Cycle {cycle} disposeMs={timer.ElapsedMilliseconds} mappedDelta={MmapHandle.LiveMappedBytes - mappedBefore} "
                + $"nativeDelta={NativeBuffer.LiveBytes - nativeBefore}");
            Assert.Equal(mappedBefore, MmapHandle.LiveMappedBytes);
            Assert.Equal(nativeBefore, NativeBuffer.LiveBytes);
            Assert.Empty(pipeline.OwnedWeights());
            Assert.All(retained, weight =>
            {
                Assert.Equal(0L, weight.OwnedHostBytes);
                Assert.Throws<ObjectDisposedException>(() => { _ = weight.AsReadOnlySpan<float>(); });
            });
        }
    }
}
