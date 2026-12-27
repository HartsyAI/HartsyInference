using HartsyInference.Core.Exceptions;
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

    private string Save(string name, DType type, bool differentWidth = false)
    {
        string path = Path.Combine(_root.FullName, name + ".safetensors");
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        void Add(string key, params long[] dimensions) => weights.Add(key, new Tensor(new TensorShape(dimensions), type));
        try
        {
            Add("patch_embedding.weight", 128, 16, 1, 2, 2);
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
