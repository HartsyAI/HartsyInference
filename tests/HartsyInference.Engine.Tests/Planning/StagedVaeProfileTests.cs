using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.HostMemory;

public sealed class StagedVaeProfileTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "staged-vae-" + Guid.NewGuid().ToString("N"));
    private readonly IDisposable _knobs;
    private readonly string _vae;

    public StagedVaeProfileTests()
    {
        Directory.CreateDirectory(_root);
        _knobs = UseModels(_root);
        _vae = ModelDownloader.TargetPath(SideModels.SdxlVae);
        Assert.StartsWith(_root + Path.DirectorySeparatorChar, _vae);
        Directory.CreateDirectory(Path.GetDirectoryName(_vae)!);
    }

    public void Dispose()
    {
        _knobs.Dispose();
        Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public async Task MissingVaeMakesCpuPreviewUnknownAndBlocksAProposedHardLimitBeforeLoading()
    {
        ModelSpec spec = Checkpoint();
        using InferenceEngine engine = new("cpu");
        HostMemoryReading machine = new(16L << 30, 8L << 30, 12L << 30);
        engine.HostMemoryProbe = () => machine;
        MemoryPolicy memory = new() { RamLimit = "8GiB" };
        MemoryEstimateRequest work = new(512, 512) { Memory = memory };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, work);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Contains("VAE", fit.Reason);

        HostMemoryDevice cpu = HostMemoryDevice.Of(engine.Backend, 0, VramPolicy.For(VramTier.Auto));
        NotSupportedException refused = Assert.Throws<NotSupportedException>(() =>
            RecipeMemoryAdmission.Admit(spec, work, machine, cpu, engine.Backend, memory, PlacementConfig.Single,
                cached: false, idleBytes: 0, CancellationToken.None, _ => engine.Backend));
        Assert.Equal(fit.Reason, refused.Message);
    }

    [Fact]
    public void ExternalVaeTracksArrivalReplacementAndRemovalForHostAndDevice()
    {
        ModelSpec spec = Checkpoint();
        CheckpointMemoryProfile missing = CheckpointMemoryProfile.For(spec);
        Assert.True(missing.StagesAllWeights);
        Assert.Contains("VAE", missing.MissingStagedComponent);
        Assert.Same(missing, CheckpointMemoryProfile.ForStagedCpu(spec));

        WriteVae(8, DType.F16);
        CheckpointMemoryProfile resolved = CheckpointMemoryProfile.For(spec);
        Assert.NotSame(missing, resolved);
        Assert.Same(resolved, CheckpointMemoryProfile.For(spec));
        Assert.Null(resolved.MissingStagedComponent);
        Assert.Equal((64 + 8) * 4, resolved.HostEstimate(false).StagedBytes);
        Assert.Equal((64 + 8) * 2, resolved.HostEstimate(false).MappedBytes);
        Assert.Equal(8 * 4, DecodeWeights(resolved));
        HostMemoryEstimate host = resolved.HostEstimate(false);
        MemoryPolicy noStorage = new() { StorageOffload = "off" };
        Assert.Equal(host.TotalBytes, RecipeMemoryAdmission.CheckHostLimit(host, noStorage, false, cached: false));
        Assert.Equal(host.OwnedBytes, RecipeMemoryAdmission.CheckHostLimit(host, noStorage, false, cached: true));

        DateTime written = File.GetLastWriteTimeUtc(_vae);
        WriteVae(32, DType.F32);
        File.SetLastWriteTimeUtc(_vae, written);
        CheckpointMemoryProfile resized = CheckpointMemoryProfile.For(spec);
        Assert.Equal((64 + 32) * 4, resized.HostEstimate(false).StagedBytes);
        Assert.Equal(32 * 4, DecodeWeights(resized));

        File.SetLastWriteTimeUtc(_vae, written.AddMinutes(1));
        Assert.NotSame(resized, CheckpointMemoryProfile.For(spec));
        File.Delete(_vae);
        Assert.NotNull(CheckpointMemoryProfile.For(spec).MissingStagedComponent);
    }

    [Fact]
    public void CacheUsesTheCurrentModelsRootAndDoesNotTrustUnreadableFiles()
    {
        ModelSpec spec = Checkpoint();
        File.WriteAllText(_vae, "incomplete");
        Assert.NotNull(CheckpointMemoryProfile.For(spec).MissingStagedComponent);
        WriteVae(8, DType.F32);
        Assert.Equal(32, DecodeWeights(CheckpointMemoryProfile.For(spec)));
        using (UseModels(Path.Combine(_root, "other")))
        {
            Assert.NotNull(CheckpointMemoryProfile.For(spec).MissingStagedComponent);
        }
        Assert.Equal(32, DecodeWeights(CheckpointMemoryProfile.For(spec)));
    }

    [Theory]
    [InlineData("vae.decoder.conv_in.weight")]
    [InlineData("first_stage_model.unused")]
    public void UnconvertedPrefixesDoNotHideTheExternalVae(string ignoredKey)
    {
        ModelSpec spec = Checkpoint(ignoredKey);
        Assert.NotNull(CheckpointMemoryProfile.For(spec).MissingStagedComponent);
        WriteVae(8, DType.F32);
        CheckpointMemoryProfile resolved = CheckpointMemoryProfile.For(spec);
        Assert.Equal((64 + 8) * 4, resolved.HostEstimate(false).StagedBytes);
        Assert.Equal(8 * 4, DecodeWeights(resolved));
    }

    [Fact]
    public void BundledVaeIgnoresAnUnreadableExternalFile()
    {
        ModelSpec spec = Checkpoint("first_stage_model.decoder.conv_in.weight");
        File.WriteAllText(_vae, "incomplete");
        CheckpointMemoryProfile profile = CheckpointMemoryProfile.For(spec);
        Assert.Null(profile.MissingStagedComponent);
        Assert.Equal((64 + 2) * 4, profile.HostEstimate(false).StagedBytes);
        Assert.Equal(2 * 4, DecodeWeights(profile));
        WriteVae(8, DType.F32);
        Assert.Same(profile, CheckpointMemoryProfile.For(spec));
    }

    private ModelSpec Checkpoint(string? extraKey = null)
    {
        string path = Path.Combine(_root, "sdxl.safetensors");
        using Tensor unet = new(new TensorShape(8, 8), DType.F16);
        using Tensor extra = new(new TensorShape(2), DType.F16);
        Dictionary<string, Tensor> tensors = new() { ["model.diffusion_model.input_blocks.0.0.weight"] = unet };
        if (extraKey is not null) tensors.Add(extraKey, extra);
        SafeTensorsWriter.Save(path, tensors);
        return new ModelSpec { Modality = Modality.Image, Requested = "sdxl", LocalPath = path };
    }

    private void WriteVae(int elements, DType type)
    {
        using Tensor weight = new(new TensorShape(elements), type);
        SafeTensorsWriter.Save(_vae, new Dictionary<string, Tensor> { ["decoder.conv_in.weight"] = weight });
    }

    private static long DecodeWeights(CheckpointMemoryProfile profile) =>
        profile.Estimate(new(512, 512), static _ => false).Phases.Single(phase => phase.Component == MemoryComponent.Vae).WeightBytes;

    private static IDisposable UseModels(string root) => KnobProfile.Create("staged-vae")
        .With(EngineKnobs.SideModelAutofetch, false).With(EngineKnobs.ModelsRoot, root).Push();
}
