using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class FastFramesTransformerTests
{
    private const int Width = 1536;
    private const string Prefix = FastFramesRecipe.GeneratorKeyPrefix;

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
    private static List<PytorchTensorDescriptor> Generator(int layers, bool normBias)
    {
        List<PytorchTensorDescriptor> tensors =
        [
            Descriptor("patch_embedding.weight", Width, 16, 1, 2, 2),
            Descriptor("head.modulation", 1, 2, Width),
            Descriptor("head.head.weight", 64, Width),
        ];
        foreach (string projection in new[] { "time_embedding.0", "time_embedding.2", "time_projection.1", "text_embedding.0", "text_embedding.2" })
            tensors.Add(Descriptor(projection + ".weight", 1, 1));
        for (int i = 0; i < layers; i++)
        {
            string block = $"blocks.{i}.";
            tensors.Add(Descriptor(block + "modulation", 1, 6, Width));
            tensors.Add(Descriptor(block + "norm3.weight", Width));
            if (normBias) tensors.Add(Descriptor(block + "norm3.bias", Width));
            foreach (string attention in new[] { "self_attn.", "cross_attn." })
            {
                tensors.Add(Descriptor(block + attention + "norm_q.weight", Width));
                tensors.Add(Descriptor(block + attention + "norm_k.weight", Width));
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
