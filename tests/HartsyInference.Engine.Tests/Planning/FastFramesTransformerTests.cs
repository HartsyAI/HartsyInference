using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Tests.Services;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(HostMemoryCountersCollection.Name)]
public sealed class FastFramesTransformerTests
{
    private const int Width = 1536;
    private const string Prefix = FastFramesRecipe.GeneratorKeyPrefix;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void WanPatchCopyIsReleasedAfterFailedLoadReplacementAndDisposal(bool backboneOnly)
    {
        Dictionary<string, Tensor> staged = Generator(1, true).ToDictionary(
            t => t.Name[Prefix.Length..], t => new Tensor(t.Shape, DType.F32));
        try
        {
            Dictionary<string, Tensor> weights = WanVideoCheckpointConverter.Convert(staged).Transformer;
            using WanVideoTransformer transformer = new(WanConfigDetector.Detect(weights));
            Tensor source = weights["patch_embedding.weight"];
            source.AsSpan<float>()[0] = 7f;
            void Load()
            {
                if (backboneOnly) transformer.LoadBackbone(weights);
                else transformer.LoadWeights(weights);
            }
            string missing = backboneOnly ? "condition_embedder.time_embedder.linear_1.weight" : "proj_out.weight";
            Tensor output = weights[missing];
            weights.Remove(missing);
            if (backboneOnly) weights.Remove("proj_out.weight");
            PatchProbe probe = new();
            Assert.Null(Tensor.LifetimeProbe);
            Tensor.LifetimeProbe = probe;
            try
            {
                Assert.Throws<KeyNotFoundException>(Load);
            }
            finally
            {
                Tensor.LifetimeProbe = null;
            }
            Assert.Equal(0, Assert.Single(probe.Copies).OwnedHostBytes);
            weights.Add(missing, output);
            Load();
            Tensor first = Assert.Single(transformer.EnumerateWeights().Except(weights.Values));
            Assert.Equal(7f, first.AsReadOnlySpan<float>()[0]);
            Load();
            Assert.Equal(0, first.OwnedHostBytes);
            Tensor second = Assert.Single(transformer.EnumerateWeights().Except(weights.Values));
            Assert.Equal(Width * 64L * sizeof(float), second.OwnedHostBytes);
            transformer.Dispose();
            Assert.Equal(0, second.OwnedHostBytes);
            Assert.Throws<ObjectDisposedException>(Load);
            Assert.Equal(7f, source.AsReadOnlySpan<float>()[0]);
        }
        finally
        {
            foreach (Tensor tensor in staged.Values) tensor.Dispose();
        }
    }

    private sealed class PatchProbe : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        internal List<Tensor> Copies { get; } = [];

        public override void OnMaterializing(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId == _thread) Copies.Add(tensor);
        }

        public override void OnCreated(Tensor tensor) { }
        public override void OnDisposed(Tensor tensor, bool alreadyDisposed) { }
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void OneBlockMatchesTheCopiesOwnedByTheWanLoader(bool cpu, bool normBias)
    {
        List<PytorchTensorDescriptor> descriptors = Generator(1, normBias);
        FastFramesTransformer plan = FastFramesTransformer.Read(descriptors, cpu);
        DType target = FastFramesRecipe.GeneratorType(cpu);
        Dictionary<string, Tensor> staged = descriptors.ToDictionary(t => t.Name[Prefix.Length..], t => new Tensor(t.Shape, target));
        try
        {
            Dictionary<string, Tensor> converted = WanVideoCheckpointConverter.Convert(staged).Transformer;
            using WanVideoTransformer transformer = new(WanConfigDetector.Detect(converted));
            transformer.LoadWeights(converted);
            Tensor[] copies = transformer.EnumerateWeights().Except(staged.Values).ToArray();
            try
            {
                Assert.All(copies, t => Assert.Equal(DType.F32, t.DType));
                Assert.Equal(copies.Sum(t => t.ElementCount * sizeof(float)), plan.Retained);
                Assert.Equal((cpu ? 1L : 2L) * Width * 64 * sizeof(float), plan.Peak);
                Assert.Equal(cpu ? 1 : normBias ? 9 : 8, copies.Length);
            }
            finally
            {
                foreach (Tensor copy in copies) copy.Dispose();
            }
        }
        finally
        {
            foreach (Tensor tensor in staged.Values) tensor.Dispose();
        }
    }

    [Theory]
    [InlineData(".safetensors")]
    [InlineData(".bin")]
    public void CpuSafetensorsChargeOnlyWidenedCopiesAndTheWanPatch(string extension)
    {
        string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}{extension}");
        Dictionary<string, Tensor> original = Generator(1, true).ToDictionary(t => t.Name[Prefix.Length..],
            t => new Tensor(t.Shape, t.Name.EndsWith("modulation", StringComparison.Ordinal) ? DType.F16 : t.DType));
        List<IDisposable> loaders = [];
        try
        {
            SafeTensorsWriter.Save(path, original);
            SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
            (FastFramesTransformer plan, long copies) = FastFramesTransformer.ReadCpu(header);
            Assert.True(FastFramesLoadProfile.Supports(path, cpu: true));
            Assert.False(FastFramesLoadProfile.Supports(path, cpu: false));
            Assert.Equal(original.Values.Where(t => t.DType != DType.F32).Sum(t => t.ElementCount * sizeof(float)), copies);
            Dictionary<string, Tensor> weights = FastFramesRecipe.LoadTransformer(path, DType.F32, castForCpu: true, loaders);
            Assert.All(weights.Values, t => Assert.Equal(DType.F32, t.DType));
            Assert.Equal(copies, weights.Values.Sum(t => t.OwnedHostBytes));
            using WanVideoTransformer transformer = new(WanConfigDetector.Detect(weights));
            transformer.LoadWeights(weights);
            Tensor patch = Assert.Single(transformer.EnumerateWeights().Except(weights.Values));
            Assert.Equal(plan.Retained, patch.OwnedHostBytes);
            Assert.Equal(plan.Retained, plan.Peak);
        }
        finally
        {
            foreach (IDisposable loader in loaders) loader.Dispose();
            foreach (Tensor tensor in original.Values) tensor.Dispose();
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(5, 2)]
    [InlineData(81, 21)]
    public void LargeCpuProfileSeparatesMappedBf16FromF32CommitAndRollout(int frames, int latents)
    {
        const int width = 5120;
        const int layers = 40;
        Dictionary<string, SafeTensorDescriptor> descriptors = new(StringComparer.Ordinal);
        long copies = 0;
        long fileLength = 4096;
        foreach (PytorchTensorDescriptor t in Generator(layers, true, width))
        {
            string name = t.Name[Prefix.Length..];
            // Preserve the cheap synthetic fixture but include a real attention matrix in every layer.
            TensorShape shape = name.EndsWith("self_attn.q.weight", StringComparison.Ordinal)
                ? new TensorShape(width, width) : t.Shape;
            long bytes = Tensor.ComputeByteSize(shape, t.DType);
            descriptors.Add(name, new SafeTensorDescriptor
            {
                Name = name, Shape = shape, DType = t.DType, ByteLength = bytes, DataOffset = fileLength - 4096,
            });
            fileLength += bytes;
            if (t.DType == DType.BF16) copies += 2 * bytes;
        }
        SafeTensorHeader header = new()
        {
            Tensors = descriptors, FileLength = fileLength, Metadata = null, HeaderLength = 4088, DataStart = 4096,
        };
        FastFramesLoadProfile profile = FastFramesLoadProfile.FromCpuHeader(header, new(600, 100, 120),
            new(800, 200, 220) { DecoderConfig = new(InputDim: width) },
            new(1000, 300, 320, 40, 60), cpuText: true, frames, offload: false);
        HostMemoryEstimate estimate = profile.Estimate;
        HostVideoBudget video = Assert.IsType<HostVideoBudget>(estimate.Video);
        Assert.Equal(2L * layers * latents * 1560 * width * sizeof(float), video.FrameCacheBytes);
        Assert.Equal(3L * Math.Min(2, latents) * 1536 * 1560 * sizeof(float), video.DecoderHistoryBytes);
        long peak = copies + width * 64 * sizeof(float) + 100 + 200 + 300 + 40 + video.RequiredBytes;
        Assert.Equal(peak, estimate.OwnedBytes);
        Assert.Equal(fileLength + 2400, estimate.MappedBytes);
        Assert.Equal(peak + estimate.MappedBytes, estimate.LoadPeakWithMappings);
        HostMemoryReading machine = new(128L << 30, peak, peak - 1);
        MemoryFit fit = profile.Preview(machine, new(), VramTier.Auto);
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal(peak, fit.Host!.Load!.CommitBytes);
        OutOfHostMemoryException refused = Assert.Throws<OutOfHostMemoryException>(() =>
            profile.Admit(machine, new(), cached: false, default));
        Assert.Equal(peak, refused.RequiredBytes);
        Assert.Equal(peak - 1, refused.AvailableBytes);
        Assert.Equal(MemoryFitVerdict.Unknown,
            profile.Preview(machine with { AvailableCommitBytes = peak }, new(), VramTier.Auto).Verdict);
        MemoryFit warm = profile.Preview(machine, new(), VramTier.Auto, missingBias: 0);
        Assert.Equal(video.RequiredBytes, warm.Host!.Load!.RequiredBytes);
    }

    [Fact]
    public void AllThirtyBlocksOutliveTheTemporaryPatchCast()
    {
        List<PytorchTensorDescriptor> descriptors = Generator(30, true);
        FastFramesTransformer gpu = FastFramesTransformer.Read(descriptors, cpu: false);
        // Patch rows, final modulation, then six modulation rows and six norm vectors per layer.
        long retained = (64L + 2 + 30 * 12) * Width * sizeof(float);
        Assert.Equal(new FastFramesTransformer(retained, retained) { Width = Width, Layers = 30 }, gpu);
        long patch = 64L * Width * sizeof(float);
        Assert.Equal(new FastFramesTransformer(patch, patch) { Width = Width, Layers = 30 }, FastFramesTransformer.Read(descriptors, cpu: true));
    }

    [Theory]
    [InlineData("img_emb.proj.0.weight")]
    [InlineData("blocks.0.cross_attn.k_img.weight")]
    [InlineData("blocks.0.ffn.0.weight_scale")]
    [InlineData("transformer.patch_embedding.weight")]
    public void AForeignVariantOrDuplicateMappedNameIsNotCountedAsPlainWan(string key)
    {
        List<PytorchTensorDescriptor> descriptors = Generator(1, true);
        descriptors.Add(Descriptor(key, Width));
        Assert.Throws<NotSupportedException>(() => FastFramesTransformer.Read(descriptors, cpu: false));
    }

    [Fact]
    public void MissingMandatoryNormIsReportedEvenIfTheCpuWouldBorrowIt()
    {
        List<PytorchTensorDescriptor> descriptors = Generator(1, true);
        descriptors.RemoveAll(t => t.Name == Prefix + "blocks.0.norm3.weight");
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => FastFramesTransformer.Read(descriptors, cpu: true));
        Assert.Contains("blocks.0.norm2.weight", error.Message);
    }

    [Fact]
    public void DiscontinuousLayersDoNotProduceAPartialEstimate()
    {
        List<PytorchTensorDescriptor> descriptors = Generator(3, true);
        descriptors.RemoveAll(t => t.Name.StartsWith(Prefix + "blocks.1.", StringComparison.Ordinal));
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => FastFramesTransformer.Read(descriptors, cpu: false));
        Assert.Contains("block 1", error.Message);
    }

    // Only the patch, head and widened tensors need full shapes for this load-only check.
    // The other projections are borrowed and never multiplied.
    private static List<PytorchTensorDescriptor> Generator(int layers, bool normBias, int width = Width)
    {
        List<PytorchTensorDescriptor> tensors =
        [
            Descriptor("patch_embedding.weight", width, 16, 1, 2, 2),
            Descriptor("head.modulation", 1, 2, width),
            Descriptor("head.head.weight", 64, width),
        ];
        foreach (string projection in new[] { "time_embedding.0", "time_embedding.2", "time_projection.1", "text_embedding.0", "text_embedding.2" })
            tensors.Add(Descriptor(projection + ".weight", 1, 1));
        for (int i = 0; i < layers; i++)
        {
            string block = $"blocks.{i}.";
            tensors.Add(Descriptor(block + "modulation", 1, 6, width));
            tensors.Add(Descriptor(block + "norm3.weight", width));
            if (normBias) tensors.Add(Descriptor(block + "norm3.bias", width));
            foreach (string attention in new[] { "self_attn.", "cross_attn." })
            {
                tensors.Add(Descriptor(block + attention + "norm_q.weight", width));
                tensors.Add(Descriptor(block + attention + "norm_k.weight", width));
                foreach (string projection in new[] { "q", "k", "v", "o" })
                    tensors.Add(Descriptor(block + attention + projection + ".weight", 1, 1));
            }
            tensors.Add(Descriptor(block + "ffn.0.weight", 1, 1));
            tensors.Add(Descriptor(block + "ffn.2.weight", 1, 1));
        }
        return tensors;
    }

    private static PytorchTensorDescriptor Descriptor(string key, params long[] shape) =>
        new() { Name = Prefix + key, Shape = new TensorShape(shape), DType = key.Contains("norm", StringComparison.Ordinal) ? DType.F32 : DType.BF16 };
}
