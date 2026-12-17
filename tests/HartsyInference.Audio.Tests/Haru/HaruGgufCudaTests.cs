using HartsyInference.Audio.Models.Haru;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Haru;

/// <summary>The tiny Haru-122B trunk with its experts kept packed (GGUF NVFP4, one output scale per expert and projection) on a CUDA device, the
/// way the 122B runs: resident, then through a device expert cache that holds every expert, then through one that holds two per layer so experts
/// are evicted and uploaded again. Each answers to the upstream PyTorch outputs, and the cache's uploads, hits and misses are written down.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class HaruGgufCudaTests(ITestOutputHelper output)
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Haru");

    private static string Fixture(string name) => Path.Combine(Dir, name);

    /// <summary>The CUDA backend rounds activations to 16 bits for the matmuls (the packed values themselves are exact), so it answers the F32 reference
    /// to that rounding and not to 5e-5. A placeholder until the first device run; it is then set from that measurement.</summary>
    private const float Tolerance = 3e-2f;

    /// <summary>What a cached run may add to the resident run's error: the cache changes where an expert lives, not a value, so the two must agree
    /// to a tenth of the resident error (and one part in a million, below which the numbers are noise).</summary>
    private static void AssertAsCloseAsTheResidentRun(string label, float resident, float cached) =>
        Assert.True(MathF.Abs(cached - resident) <= 0.1f * resident + 1e-6f, $"{label}: resident error {resident:E3}, cached error {cached:E3}");

    private enum Cache { None, HoldsEveryExpert, HoldsTwoPerLayer }

    private (float Hidden, float Logits, ExpertCacheStats? Uploads, MoeOffloadStats? Where) Run(Cache cache)
    {
        HaruConfig config = HaruConfig.FromJson(File.ReadAllText(Fixture("haru_moe_tiny_config.json"))
            .Replace("\"num_experts\": 6", "\"num_experts\": 8", StringComparison.Ordinal));
        using HaruGgufCheckpoint checkpoint = HaruGgufCheckpoint.Open(Fixture("haru_moe_tiny.gguf"), [Fixture("haru_moe_tiny_audio.safetensors")],
            capacity: 64, dequantizeToF32: false);
        using HaruLm lm = new(config, checkpoint.Speech, checkpoint.TakeTrunk(), capacity: 64);
        using CudaBackend backend = GpuDevices.OpenCuda();
        MoeExpertOffload? offload = null;
        try
        {
            if (cache != Cache.None)
            {
                // One routed expert is its gate, up and down projections, the first three tensors the model lists.
                long perExpert = lm.Trunk.EnumerateExpertWeights().Take(3).Sum(static t => t.DType.ComputeByteCount(t.ElementCount));
                long budget = cache == Cache.HoldsEveryExpert ? 1L << 30 : 2 * perExpert * config.Lm.NumLayers;
                offload = ExpertOffloadSetup.AttachDeviceOnly(backend, lm.Trunk, budget, "[HaruGgufCudaTests]");
            }
            // A small cache swaps an expert out only for one routed often enough to outscore it (MoeExpertOffload.AdmitMinScore), which one forward
            // never reaches; the same prompt run again and again does, and each pass is checked against the reference.
            int passes = cache == Cache.None ? 1 : 16;
            float hidden = 0f, logits = 0f;
            for (int pass = 0; pass < passes; pass++)
            {
                (hidden, logits, _) = HaruReferenceModel.CompareLanguageModel(lm, config, backend, Fixture("haru_moe_tiny_expected.safetensors"));
                Assert.True(hidden < Tolerance && logits < Tolerance, $"{cache}, pass {pass}: hidden {hidden:E3}, logits {logits:E3}");
            }
            return (hidden, logits, offload?.CacheBase.Stats, offload?.Stats);
        }
        finally
        {
            offload?.Dispose();
        }
    }

    [CudaDeviceFact]
    public void PackedExperts_RunOnTheDevice_ResidentOrThroughTheCache_AndAnEvictedExpertUploadsAgain()
    {
        (float hidden, float logits, _, _) = Run(Cache.None);
        output.WriteLine($"packed experts, resident: hidden states {hidden:E3}, text logits {logits:E3}");
        Assert.True(hidden < Tolerance && logits < Tolerance, $"resident: hidden {hidden:E3}, logits {logits:E3}");

        (float hiddenAll, float logitsAll, ExpertCacheStats? all, MoeOffloadStats? whereAll) = Run(Cache.HoldsEveryExpert);
        Report("cache holds every expert", hiddenAll, logitsAll, all!.Value, whereAll!.Value);
        Assert.True(hiddenAll < Tolerance && logitsAll < Tolerance, $"cache holds every expert: hidden {hiddenAll:E3}, logits {logitsAll:E3}");
        AssertAsCloseAsTheResidentRun("cache holds every expert, hidden", hidden, hiddenAll);
        AssertAsCloseAsTheResidentRun("cache holds every expert, logits", logits, logitsAll);
        Assert.Equal(0, all.Value.Evictions);
        Assert.True(all.Value.Hits > 0, "an expert uploaded once must be found resident the next time it is routed");

        (float hiddenTwo, float logitsTwo, ExpertCacheStats? two, MoeOffloadStats? whereTwo) = Run(Cache.HoldsTwoPerLayer);
        Report("cache holds two per layer", hiddenTwo, logitsTwo, two!.Value, whereTwo!.Value);
        Assert.True(hiddenTwo < Tolerance && logitsTwo < Tolerance, $"cache holds two per layer: hidden {hiddenTwo:E3}, logits {logitsTwo:E3}");
        AssertAsCloseAsTheResidentRun("cache holds two per layer, hidden", hidden, hiddenTwo);
        AssertAsCloseAsTheResidentRun("cache holds two per layer, logits", logits, logitsTwo);
        Assert.True(two.Value.Evictions > 0, "a cache smaller than the routed set must evict");
        Assert.True(whereTwo!.Value.StreamedExperts > whereAll!.Value.StreamedExperts,
            "an expert the cache does not hold is served from a per-call upload, so a smaller cache misses more");
        Assert.True(whereTwo.Value.StreamedBytes > 0, "every per-call upload is counted in bytes");
    }

    private void Report(string label, float hidden, float logits, ExpertCacheStats cache, MoeOffloadStats where) =>
        output.WriteLine($"{label}: hidden {hidden:E3}, logits {logits:E3}; admitted {where.Admitted} experts / {cache.BytesUploaded} bytes, hits {cache.Hits}, "
            + $"evictions {cache.Evictions}, per-call uploads {where.StreamedExperts} experts / {where.StreamedBytes} bytes / {where.StreamedWaitTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1} ms waited, resident {cache.ResidentExperts} experts / {cache.ResidentBytes} bytes; rows resident {where.ResidentRows}, "
            + $"streamed {where.StreamedRows}, host {where.HostRows}, admitted {where.Admitted}");
}
