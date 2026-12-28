using System.Diagnostics;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests;
using HartsyInference.Vision.Dinov2;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Local CPU checkpoint replay. Never download weights or use a shared inference service.</summary>
[Collection(HostMemoryCountersCollection.Name)]
[Trait("Category", "Integration")]
public sealed class Dinov2MemoryIntegrationTests(ITestOutputHelper output)
{
    [RealWeightsFact("HARTSY_DINOV2_EMBED")]
    public async Task InstalledEmbeddingMatchesForecastOnColdWarmAndUnload()
    {
        string path = Environment.GetEnvironmentVariable("HARTSY_DINOV2_EMBED")!;
        ModelSpec spec = ModelResolver.Resolve("clip", path, Modality.Vision);
        Assert.Equal("DINOv2", VisionService.DinoEmbedding(spec));
        using InferenceEngine engine = new("cpu");
        VisionRequest request = new()
        {
            Mode = VisionMode.Embed, Image = new ImageData { Width = 2, Height = 1, Rgb = [21, 12, 250, 93, 47, 194] },
        };
        MemoryEstimateRequest work = new(2, 1);
        long native = NativeBuffer.LiveBytes, mapped = MmapHandle.LiveMappedBytes;
        float[] first = await Run(cached: false);
        float[] second = await Run(cached: true);
        Assert.Equal(first, second);

        async Task<float[]> Run(bool cached)
        {
            MemoryPolicy limits = new() { Retention = cached ? "unload" : "auto", RamReserve = "64MiB" };
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, work with { Memory = limits });
            Assert.True(fit.Verdict == MemoryFitVerdict.Resident, fit.Reason);
            ImageEmbeddingBudget budget = Assert.IsType<ImageEmbeddingBudget>(fit.Host!.ImageEmbedding);
            Assert.Equal(cached, budget.Cached);
            if (cached)
            {
                if (fit.Host.Estimate.MappedBytes == 0) Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
                else Assert.True(MmapHandle.LiveMappedBytes > mapped);
            }
            MemoryPolicy tight = limits with { RamLimit = "1MiB" };
            MemoryFit denied = await engine.MemoryEstimation.AssessAsync(spec, work with { Memory = tight });
            Assert.Equal(MemoryFitVerdict.Infeasible, denied.Verdict);
            HartsyInferenceException failure = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
                engine.Vision.RunAsync(spec, request with { Memory = tight }));
            Assert.Equal(denied.Reason, failure.Message);
            Assert.Equal(cached ? 1 : 0, engine.VisionInternal.CachedModelCount);
            long initial = NativeBuffer.LiveBytes;
            VisionStorageProbe probe = new(initial, MmapHandle.LiveMappedBytes);
            VisionResult result;
            using Process process = Process.GetCurrentProcess();
            long start = process.WorkingSet64;
            Stopwatch timer = Stopwatch.StartNew();
            Tensor.LifetimeProbe = probe;
            try { result = await engine.Vision.RunAsync(spec, request with { Memory = limits }); }
            finally { Tensor.LifetimeProbe = null; }
            timer.Stop();
            process.Refresh();
            long retained = NativeBuffer.LiveBytes - native, retainedMapping = MmapHandle.LiveMappedBytes - mapped;
            output.WriteLine($"cached={cached} seconds={timer.Elapsed.TotalSeconds:F3} required={budget.RequiredBytes} "
                + $"free={budget.AvailableBytes} reserve={budget.ReserveBytes} commit={budget.CommitBytes} "
                + $"commitFree={budget.CommitAvailableBytes} nativeAndScratch={probe.WithScratch} mapping={probe.Mapped} "
                + $"retained={retained} retainedMapping={retainedMapping} startWs={start} peakWs={process.PeakWorkingSet64}");
            Assert.InRange(probe.WithScratch, 1, budget.CommitBytes);
            Assert.Equal(cached ? 0 : budget.WeightCopyBytes, retained);
            if (cached) Assert.Equal(0, retainedMapping);
            Assert.Equal(cached ? 0 : 1, engine.VisionInternal.CachedModelCount);
            float[] vector = Assert.IsType<float[]>(result.Embedding);
            Assert.Contains(vector.Length, new[] { Dinov2Preset.Small.HiddenSize, Dinov2Preset.Base.HiddenSize,
                Dinov2Preset.Large.HiddenSize, Dinov2Preset.Giant.HiddenSize });
            Assert.All(vector, value => Assert.True(float.IsFinite(value)));
            Assert.InRange(vector.Sum(x => (double)x * x), 0.9999, 1.0001);
            return vector;
        }
    }
}
