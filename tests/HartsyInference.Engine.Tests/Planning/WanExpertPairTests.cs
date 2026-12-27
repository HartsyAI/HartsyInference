using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class WanExpertPairTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("hartsy-wan-dual-");

    public void Dispose() => _root.Delete(recursive: true);

    [Theory]
    [InlineData("Image", 832, 480)]
    [InlineData("Model Preferred", 512, 320)]
    [InlineData(null, 528, 304)]
    public async Task InitialFrameUsesTheSamePatchGridForAllPhases(string? resolution, int width, int height)
    {
        ModelSpec spec = Spec(Save("image", DType.F16, channels: 36));
        using InferenceEngine engine = new("cpu");
        MemoryEstimateRequest work = new(512, 320, 25) { VideoInput = new VideoInputGeometry(833, 479, resolution) };
        MemoryEstimateRequest grid = WanVideoRecipe.ResolveGrid(work, 16);
        Assert.Equal((width, height), (grid.Width, grid.Height));
        MemoryEstimate actual = await engine.MemoryEstimation.EstimateAsync(spec, work);
        MemoryEstimate expected = await engine.MemoryEstimation.EstimateAsync(spec, new MemoryEstimateRequest(width, height, 25));
        Assert.Equal(expected.Phases.Select(p => p.ActivationBytes), actual.Phases.Select(p => p.ActivationBytes));
    }

    [Fact]
    public async Task ConcatConditioningUsesStreamedGroupsAndCacheBesideTheWarmTransformer()
    {
        ModelSpec concat = Spec(Save("image", DType.F16, channels: 36));
        ModelSpec plain = Spec(Save("text", DType.F16));
        string low = Save("low", DType.F16, channels: 36);
        using InferenceEngine engine = new("cpu");
        async Task<long> Workspace(ModelSpec spec, int width, int height, int frames, string? swap = null)
        {
            MemoryEstimate estimate = await engine.MemoryEstimation.EstimateAsync(spec,
                new MemoryEstimateRequest(width, height, frames) { VideoSwapModel = swap });
            return estimate.Phases.Single(p => p.Component == MemoryComponent.Vae).ActivationBytes;
        }

        // The 3 GiB decode floor covers smaller clips, including the earlier whole-clip OOM geometry.
        const long floor = 3L << 30;
        Assert.Equal(floor, await Workspace(concat, 512, 320, 25));
        Assert.Equal(floor, await Workspace(plain, 832, 480, 25));
        long encode = await Workspace(concat, 832, 480, 25);
        Assert.InRange(encode, 7L << 30, 8L << 30);
        Assert.Equal(encode, await Workspace(concat, 832, 480, 25, low));
        // Four extra RGB frames add a single prior group's 32-channel posterior, not four full convolutions.
        Assert.Equal(encode + 32L * (832 / 8) * (480 / 8) * sizeof(float), await Workspace(concat, 832, 480, 29));

        VramPolicy policy = VramPolicy.For(VramTier.Auto);
        MemoryPolicy memory = new() { VramLimit = "10GiB" };
        (bool, bool)? Plan(MemoryPolicy limits, bool swap = false) => WanVideoRecipePipeline.RetentionPlan(
            limits, policy, 6L << 30, 1L << 30, 1L << 30, 2L << 30, encode, swap);
        Assert.Equal((false, true), Plan(memory)!.Value);
        MemoryPolicy keep = memory with { Retention = "keep" };
        Assert.Throws<OutOfVramException>(() => Plan(keep));
        // SwapToExpert releases both experts before VAE use. No retained transformer to charge.
        Assert.Equal((false, true), Plan(keep, swap: true)!.Value);
        Assert.Throws<OutOfVramException>(() => Plan(memory with { VramLimit = "8GiB" }, swap: true));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task BothSourcesRemainMappedButOnlyTheLargerPreparedExpertRunsOnDevice(bool widerLow)
    {
        string high = Save("high", widerLow ? DType.F16 : DType.F32);
        string low = Save("low", widerLow ? DType.F32 : DType.F16);
        ModelSpec spec = Spec(high);
        MemoryEstimateRequest work = new(256, 256, 5) { VideoSwapModel = low };
        WanExpertPair pair = Assert.IsType<WanExpertPair>(WanExpertPair.Preview(spec, new WanVideoRecipe(), work).WanExperts);
        Assert.Null(pair.Missing);
        long highBytes = Measure(high, pair.High);
        long lowBytes = Measure(low, pair.Low);
        Assert.True(widerLow ? highBytes < lowBytes : highBytes > lowBytes);
        Assert.Equal(Math.Max(highBytes, lowBytes), pair.DeviceBytes);
        Assert.True(pair.ConversionPeak >= pair.High.OwnedBytes + pair.Low.OwnedBytes);
        HostMemoryEstimate host = CheckpointMemoryProfile.For(spec).HostEstimate(false, pair: pair);
        Assert.Contains(pair.High, host.Parts);
        Assert.Contains(pair.Low, host.Parts);
        Assert.Equal(pair.High.MappedBytes + pair.Low.MappedBytes,
            host.Parts.Where(part => part.Name.EndsWith("expert", StringComparison.Ordinal)).Sum(part => part.MappedBytes));
        Assert.DoesNotContain(host.Parts, part => part.Name is "denoiser" or "streaming staging");

        // Both checkpoints remain open after conversion. The temporary patch copy does not.
        long retained = host.TotalBytes - host.ConversionScratchBytes;
        MemoryPolicy noStorage = new() { StorageOffload = "off" };
        Assert.Equal(host.TotalBytes, RecipeMemoryAdmission.CheckHostLimit(host, noStorage, false, cached: false));
        Assert.Equal(retained, RecipeMemoryAdmission.CheckHostLimit(host, noStorage, false, cached: true));
        MemoryPolicy tight = noStorage with { RamLimit = (retained - 1).ToString(System.Globalization.CultureInfo.InvariantCulture) };
        Assert.Throws<OutOfHostMemoryException>(() => RecipeMemoryAdmission.CheckHostLimit(host, tight, false, cached: true));

        using InferenceEngine engine = new("cpu");
        MemoryEstimate estimate = await engine.MemoryEstimation.EstimateAsync(spec, work);
        MemoryEstimateRequest keep = work with { Memory = new MemoryPolicy { Retention = "keep" } };
        MemoryEstimate paired = await engine.MemoryEstimation.EstimateAsync(spec, keep);
        MemoryEstimate single = await engine.MemoryEstimation.EstimateAsync(spec, keep with { VideoSwapModel = null });
        Assert.False(paired.RetainDenoiser);
        Assert.True(single.RetainDenoiser);
        MemoryPhase denoise = estimate.Phases.Single(p => p.Component == MemoryComponent.Denoiser);
        Assert.Equal(pair.DeviceBytes, denoise.WeightBytes);
        Assert.False(denoise.Streamable);
        Assert.Equal(denoise.ResidentBytes, denoise.FloorBytes);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task UnprofiledPairCannotPassAPreviewOrStartALimitedLoad(bool host)
    {
        ModelSpec spec = Spec(Save("high", DType.F16));
        string low = Save("low", DType.F32, differentWidth: true);
        MemoryPolicy limits = host ? new() { RamLimit = "64GiB" } : new() { VramLimit = "64GiB" };
        VideoRequest request = new() { Prompt = string.Empty, VideoSwapModel = low, Memory = limits };
        using InferenceEngine engine = new("cpu");
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(256, 256, 5)
        {
            VideoSwapModel = low, Memory = limits,
        });
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        NotSupportedException failure = Assert.Throws<NotSupportedException>(() => engine.GetOrConstructVideoRecipeLeased(spec, request));
        Assert.Contains("low-noise", failure.Message);
        Assert.Contains("different tensor layouts", failure.Message);
    }

    [Fact]
    public void PreviewUsesTheSameCatalogExpertAndHonorsAnExplicitSwap()
    {
        string high = Save("high", DType.F16);
        string low = Save("low", DType.F32);
        string replacement = Save("replacement", DType.F16);
        ModelAsset Asset(string file, string role) => new()
        {
            Repo = "fixture", RepoPath = Path.GetFileName(file), TargetSubdir = _root.FullName, Role = role,
        };
        CatalogEntry catalog = new()
        {
            Id = "wan", DisplayName = "fixture", Architecture = "Wan", Modality = Modality.Video,
            Status = ModelStatus.Structural, Assets = [Asset(high, "transformer"), Asset(low, ModelAsset.LowNoiseExpertRole)],
        };
        ModelSpec spec = Spec(high) with { Catalog = catalog };
        WanVideoRecipe recipe = new();
        MemoryEstimateRequest work = new(256, 256, 5);
        WanExpertPair? catalogPair = WanExpertPair.Preview(spec, recipe, work).WanExperts;
        VideoRequest? resolved = InferenceEngine.WithCatalogSwapExpert(spec, new VideoRequest { Prompt = string.Empty });
        Assert.Equal(low, catalogPair?.Path);
        Assert.Equal(catalogPair, WanExpertPair.Resolve(spec, recipe, resolved));
        Assert.Equal(replacement, WanExpertPair.Preview(spec, recipe, work with { VideoSwapModel = replacement }).WanExperts?.Path);
        Assert.Null(WanExpertPair.Preview(spec with { LocalPath = replacement }, recipe, work).WanExperts);
    }

    [Fact]
    public void AnUncappedGpuSelectionDoesNotDisableSpecializedSwapping()
    {
        Assert.False(WanExpertPair.RequiresBound(MemoryPolicy.Resolve(null, new MemoryPolicy { Mode = "gpu" })));
        Assert.True(WanExpertPair.RequiresBound(MemoryPolicy.Resolve(null, new MemoryPolicy { RamReserve = "1GiB" })));
        Assert.True(WanExpertPair.RequiresBound(MemoryPolicy.Resolve(null, new MemoryPolicy { VramLimit = "1GiB" })));
    }

    [Fact]
    public void ReplacingOnlyTheLowFileChangesThePairWithoutChangingThePrimary()
    {
        ModelSpec spec = Spec(Save("high", DType.F16));
        VideoRequest request = new() { Prompt = string.Empty, VideoSwapModel = Save("low", DType.F16) };
        WanVideoRecipe recipe = new();
        WanExpertPair first = Assert.IsType<WanExpertPair>(WanExpertPair.Resolve(spec, recipe, request));
        Save("low", DType.F32);
        WanExpertPair next = Assert.IsType<WanExpertPair>(WanExpertPair.Resolve(spec, recipe, request));
        Assert.NotEqual(first.Stamp, next.Stamp);
        Assert.Equal(first.High, next.High);
        Assert.True(first.DeviceBytes < next.DeviceBytes);
        Assert.Null(WanExpertPair.Resolve(spec, recipe, request with { VideoSwapModel = null }));
    }

    private static ModelSpec Spec(string high) =>
        new() { Requested = WanVideoRecipe.Wan21_14BCompatClassId, Modality = Modality.Video, LocalPath = high };

    private static long Measure(string path, HostMemoryPart part)
    {
        using CheckpointSource source = CheckpointSource.Open(path);
        Dictionary<string, Tensor> weights = WanVideoCheckpointConverter.Convert(source.Weights).Transformer;
        using WanVideoTransformer transformer = new(WanConfigDetector.Detect(weights));
        transformer.LoadWeights(weights);
        Tensor[] prepared = transformer.EnumerateWeights().ToArray();
        Tensor[] owned = prepared.Except(weights.Values).ToArray();
        try
        {
            Assert.Equal(source.Header.Descriptors.Values.Sum(tensor => tensor.ByteLength), part.MappedBytes);
            Assert.Equal(owned.Sum(tensor => tensor.DType.ComputeByteCount(tensor.ElementCount)), part.OwnedBytes);
            return prepared.Sum(tensor => tensor.DType.ComputeByteCount(tensor.ElementCount));
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }

    private string Save(string name, DType type, bool differentWidth = false, int channels = 16)
    {
        string path = Path.Combine(_root.FullName, name + ".safetensors");
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        void Add(string key, params long[] dimensions) => weights.Add(key, new Tensor(new TensorShape(dimensions), type));
        try
        {
            Add("patch_embedding.weight", 128, channels, 1, 2, 2);
            Add("proj_out.weight", 64, 128);
            Add("scale_shift_table", 1, 2, 128);
            Add("condition_embedder.time_embedder.linear_1.weight", 128, 256);
            Add("condition_embedder.time_embedder.linear_2.weight", 128, 128);
            Add("condition_embedder.time_proj.weight", 768, 128);
            Add("condition_embedder.text_embedder.linear_1.weight", 128, 128);
            Add("condition_embedder.text_embedder.linear_2.weight", 128, 128);
            Add("blocks.0.scale_shift_table", 1, 6, 128);
            Add("blocks.0.norm2.weight", 128);
            Add("blocks.0.norm2.bias", 128);
            int width = differentWidth ? 512 : 256;
            Add("blocks.0.ffn.net.0.proj.weight", width, 128);
            Add("blocks.0.ffn.net.2.weight", 128, width);
            foreach (string attention in new[] { "attn1", "attn2" })
            {
                foreach (string op in new[] { "to_q", "to_k", "to_v", "to_out.0" })
                    Add($"blocks.0.{attention}.{op}.weight", 128, 128);
                Add($"blocks.0.{attention}.norm_q.weight", 128);
                Add($"blocks.0.{attention}.norm_k.weight", 128);
            }
            SafeTensorsWriter.Save(path, weights);
            return path;
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }
}
