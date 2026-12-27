using System.Diagnostics;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Standalone DINOv3 image embeddings without downloading or loading any real weights.</summary>
public sealed class Dinov3ImageEmbeddingTests(ITestOutputHelper output)
{
    private const string Id = "dinov3-vitl16";
    private static readonly VisionRequest Image = new()
    {
        Mode = VisionMode.Embed, Image = new ImageData { Width = 1, Height = 1, Rgb = [1, 2, 3] },
    };

    private static ModelSpec Spec(string id, string? path = null) =>
        new() { Requested = id, Catalog = ModelCatalog.Find(id), Modality = Modality.Vision, LocalPath = path };

    [Theory]
    [InlineData(Id)]
    [InlineData("clip")] // CLI default when only --model-path is supplied
    [InlineData("local-file")]
    public async Task CatalogAndHeaderSelectDinov3AndReleaseFailedLoads(string id)
    {
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".safetensors");
        try
        {
            using Tensor marker = new(new TensorShape(1, 1, 1), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor>
            {
                ["embeddings.cls_token"] = marker,
                ["embeddings.register_tokens"] = marker,
                ["embeddings.patch_embeddings.weight"] = marker,
                ["layer.0.mlp.up_proj.weight"] = marker,
            });
            using InferenceEngine engine = new("cpu");
            ModelSpec spec = Spec(id, path);
            Assert.True(VisionService.IsDinov3Embedding(spec));
            NotSupportedException error = await Assert.ThrowsAsync<NotSupportedException>(() =>
                engine.Vision.RunAsync(spec, Image));
            Assert.Contains("DINOv3 checkpoint with 1 px patches", error.Message);
            Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task ImageOnlyModelRejectsTextAndRespectsDevicePolicyBeforeLoad()
    {
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = Spec(Id);
        Assert.True(spec.Catalog!.CliDrivable);
        ArgumentException cpu = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Vision.RunAsync(spec, Image with { Memory = new() { CpuCompute = "off" } }));
        Assert.Contains("CPU execution is disabled", cpu.Message);
        ArgumentException text = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Embeddings.GenerateAsync(spec with { Modality = Modality.Embedding }, new EmbeddingRequest { Input = ["a"] }));
        Assert.Contains("images only", text.Message);
        ArgumentException detector = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Vision.RunAsync(spec, Image with { Mode = VisionMode.Detect }));
        Assert.Contains("images only", detector.Message);
        ArgumentException query = await Assert.ThrowsAsync<ArgumentException>(() =>
            engine.Vision.RunAsync(spec, Image with { Prompt = "a" }));
        Assert.Contains("images only", query.Message);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
    }

    [Fact]
    public async Task SelectorRestrictionsPrecedeBothBackendCreationAndHeaderAccess()
    {
        ModelSpec spec = Spec(Id, "absent.safetensors");
        using InferenceEngine denied = new("cuda:61329");
        MemoryPolicy allowed = new() { Devices = ["cuda:0"] };
        MemoryEstimateRequest request = new(1, 1) { Memory = allowed };
        ArgumentException preview = await Assert.ThrowsAsync<ArgumentException>(() =>
            denied.MemoryEstimation.AssessAsync(spec, request));
        ArgumentException load = await Assert.ThrowsAsync<ArgumentException>(() =>
            denied.Vision.RunAsync(spec, Image with { Memory = allowed }));
        Assert.Contains("outside the allowed", preview.Message);
        Assert.Equal(preview.Message, load.Message);
        using InferenceEngine cpu = new("cpu");
        await Assert.ThrowsAsync<ArgumentException>(() => cpu.MemoryEstimation.EstimateAsync(spec,
            request with { Memory = new() { CpuCompute = "off" } }));
    }

    private sealed class LocalDinov3FactAttribute : FactAttribute
    {
        public LocalDinov3FactAttribute()
        {
            if (!File.Exists(Environment.GetEnvironmentVariable("HARTSY_DINOV3_WEIGHTS")))
                Skip = "Set HARTSY_DINOV3_WEIGHTS to the canonical DINOv3 ViT-L/16 checkpoint.";
        }
    }

    [LocalDinov3Fact]
    [Trait("Category", "Integration")]
    public async Task CpuPreviewRefusalAndUnloadUseTheSameMappingAndBudget()
    {
        ModelSpec spec = Spec(Id, Environment.GetEnvironmentVariable("HARTSY_DINOV3_WEIGHTS"));
        using InferenceEngine engine = new("cpu", new EngineOptions { Memory = new() { RamLimit = "2GiB" } });
        MemoryPolicy tight = new() { RamLimit = "1MiB" };
        MemoryEstimateRequest work = new(1, 1);
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Resident, preview.Verdict);
        Assert.Equal(Id, preview.Estimate!.FamilyId);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        MemoryFit denied = await engine.MemoryEstimation.AssessAsync(spec, work with { Memory = tight });
        Assert.Equal(MemoryFitVerdict.Infeasible, denied.Verdict);
        async Task Refuse()
        {
            HartsyInferenceException error = await Assert.ThrowsAsync<HartsyInferenceException>(() =>
                engine.Vision.RunAsync(spec, Image with { Memory = tight }));
            Assert.Equal(denied.Reason, error.Message);
        }
        await Refuse();
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        using Process process = Process.GetCurrentProcess();
        long baseline = process.WorkingSet64;
        long peak = process.PeakWorkingSet64;
        VisionResult first = await engine.Vision.RunAsync(spec, Image);
        process.Refresh();
        output.WriteLine($"Cold forecast {preview.Host!.Estimate.TotalBytes} B. Process working set {baseline} to {process.WorkingSet64} B. Peak {peak} to {process.PeakWorkingSet64} B.");
        Assert.Equal(1024, first.Embedding!.Length);
        Assert.Equal(1, engine.VisionInternal.CachedModelCount);
        await Refuse();
        Assert.Equal(1, engine.VisionInternal.CachedModelCount);
        VisionResult second = await engine.Vision.RunAsync(spec, Image with { Memory = new() { Retention = "unload" } });
        process.Refresh();
        output.WriteLine($"After warm unload, process working set {process.WorkingSet64} B, peak {process.PeakWorkingSet64} B.");
        Assert.Equal(first.Embedding, second.Embedding);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
    }

    [Fact]
    public void ImageEmbeddingNormalizesOnlyTheClsToken()
    {
        using Tensor hidden = new(new TensorShape(1, 6, 2), DType.F32);
        Span<float> values = hidden.AsSpan<float>();
        values.Fill(100);
        values[0] = 3;
        values[1] = 4;
        float[] vector = VisionService.PoolImageCls(hidden);
        Assert.Equal(2, vector.Length);
        Assert.Equal(0.6f, vector[0], 5);
        Assert.Equal(0.8f, vector[1], 5);
    }
}
