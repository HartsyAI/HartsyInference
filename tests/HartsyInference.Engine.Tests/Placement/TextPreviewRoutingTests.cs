using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Text preview must dispatch to the requested device before trying to construct a lazy primary.</summary>
public sealed class TextPreviewRoutingTests
{
    private const string Excluded = "cuda:61330";

    [Theory]
    [InlineData(false, Excluded)]
    [InlineData(true, Excluded)]
    [InlineData(false, "vulkan")]
    [InlineData(true, "vulkan")]
    public async Task CpuTextPreviewUsesOnlyTheRequestedRouteAndPreservesTier(bool directory, string primary)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory("hartsy-preview-route-");
        try
        {
            ModelSpec spec = Fixture(root, directory);
            using InferenceEngine engine = new(primary, new EngineOptions { VramPolicy = VramPolicy.For(VramTier.Balanced) });
            TextRequest cpu = new()
            {
                Device = "cpu", Placement = "auto", Messages = [],
                Memory = new() { Devices = ["cuda:61331"] },
            };
            MemoryEstimateRequest request = new(1, 1) { Text = cpu };
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, request);
            Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
            Assert.Contains("cpu", fit.Reason, StringComparison.OrdinalIgnoreCase);
            if (directory) Assert.Contains("header is unreadable", fit.Reason, StringComparison.OrdinalIgnoreCase);
            Assert.Equal(VramTier.Balanced, fit.EffectiveTier);
            using IDisposable scope = VramPolicyScope.Push(VramPolicy.For(VramTier.Maximum));
            Assert.Equal(VramTier.Maximum, (await engine.MemoryEstimation.AssessAsync(spec, request)).EffectiveTier);
            MemoryFit overridden = await engine.MemoryEstimation.AssessAsync(spec,
                request with { Vram = new VramOverrides { Tier = VramTier.Aggressive } });
            Assert.Equal(VramTier.Aggressive, overridden.EffectiveTier);
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ForbiddenLazyOrdinalFailsPolicyBeforeBackendInitialization(bool directory)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory("hartsy-preview-denied-");
        try
        {
            ModelSpec spec = Fixture(root, directory);
            using InferenceEngine engine = new(Excluded);
            MemoryEstimateRequest request = new(1, 1)
            {
                Text = new TextRequest { Messages = [], Device = Excluded },
                Memory = new() { Devices = ["cuda:61331"] },
            };
            ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() =>
                engine.MemoryEstimation.AssessAsync(spec, request));
            Assert.Contains("outside the allowed GPU list", error.Message);
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    private static ModelSpec Fixture(DirectoryInfo root, bool directory)
    {
        string path = root.FullName;
        if (directory)
        {
            File.WriteAllText(Path.Combine(path, "config.json"), """{"model_type":"maxwell_moe"}""");
            File.WriteAllBytes(Path.Combine(path, "model.safetensors"), []);
        }
        else
        {
            path = Path.Combine(path, "model.gguf");
            using GgufWriter writer = new(path);
            writer.SetMetadata("general.architecture", "mamba");
            writer.Flush();
        }
        return new ModelSpec { Requested = path, Modality = Modality.Text, LocalPath = path };
    }
}
