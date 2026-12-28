using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class FastFramesEncoderTests
{
    private static SafeTensorDescriptor Descriptor(string name, DType type, TensorShape shape) => new()
    {
        Name = name,
        Shape = shape,
        DType = type,
        DataOffset = 0,
        ByteLength = type.ComputeByteCount(shape.ElementCount),
    };

    internal static Dictionary<string, SafeTensorDescriptor> Layout(T5TextEncoderConfig config)
    {
        Dictionary<string, SafeTensorDescriptor> tensors = new(StringComparer.Ordinal);
        void Add(string name, DType type, TensorShape shape) => tensors.Add(name, Descriptor(name, type, shape));
        void Linear(string name, int rows, int columns)
        {
            Add(name + ".weight", DType.F8E4M3, new TensorShape(rows, columns));
            Add(name + ".scale_weight", DType.F32, new TensorShape([]));
        }

        int hidden = config.DModel;
        int attention = config.DKv * config.NumHeads;
        Add("shared.weight", DType.F16, new TensorShape(config.VocabSize, hidden));
        Add("encoder.final_layer_norm.weight", DType.F16, new TensorShape(hidden));
        for (int i = 0; i < config.NumLayers; i++)
        {
            string block = $"encoder.block.{i}.layer.";
            Add(block + "0.layer_norm.weight", DType.F16, new TensorShape(hidden));
            Add(block + "1.layer_norm.weight", DType.F16, new TensorShape(hidden));
            Add(block + "0.SelfAttention.relative_attention_bias.weight", DType.F16,
                new TensorShape(config.RelativeAttentionNumBuckets, config.NumHeads));
            foreach (string name in new[] { "q", "k", "v" })
                Linear(block + "0.SelfAttention." + name, attention, hidden);
            Linear(block + "0.SelfAttention.o", hidden, attention);
            Linear(block + "1.DenseReluDense.wi_0", config.DFf, hidden);
            Linear(block + "1.DenseReluDense.wi_1", config.DFf, hidden);
            Linear(block + "1.DenseReluDense.wo", hidden, config.DFf);
        }
        return tensors;
    }

    [Fact]
    public void ReleasedHeaderCountsMappedBytesAndTwoSuccessiveOwnedCosts()
    {
        T5TextEncoderConfig config = T5TextEncoderConfig.Umt5Xxl;
        Dictionary<string, SafeTensorDescriptor> tensors = Layout(config);
        tensors["spiece_model"] = Descriptor("spiece_model", DType.U8, new TensorShape(4_548_313));
        tensors["scaled_fp8"] = Descriptor("scaled_fp8", DType.F8E4M3, new TensorShape(0));
        Assert.Equal(412, tensors.Count);
        const long fileBytes = 6_735_906_897;
        FastFramesEncoder profile = Assert.IsType<FastFramesEncoder>(FastFramesEncoder.FromDescriptors(tensors, fileBytes, config));
        Assert.Equal(fileBytes, profile.Mapped);
        // Embedding, 49 layer norms and 24 learned bias tables. The FP8 matrices remain mapped.
        Assert.Equal(4_201_594_880L, profile.Retained);
        Assert.Equal(profile.Retained, profile.Peak);
        Assert.Equal(1_610_612_736L, profile.PromptBytes);
        Assert.Equal(160L << 20, profile.CpuProjectionBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RetainedCopiesMatchPreparedEncoder(bool embeddingAlreadyFloat)
    {
        T5TextEncoderConfig config = T5TextEncoderConfig.Umt5Xxl with
        {
            NumLayers = 2, DModel = 8, NumHeads = 2, DKv = 3, DFf = 16, VocabSize = 12,
        };
        Dictionary<string, SafeTensorDescriptor> tensors = Layout(config);
        if (embeddingAlreadyFloat)
            tensors["shared.weight"] = Descriptor("shared.weight", DType.F32, new TensorShape(config.VocabSize, config.DModel));
        long mapped = tensors.Values.Sum(t => t.ByteLength);
        FastFramesEncoder profile = Assert.IsType<FastFramesEncoder>(FastFramesEncoder.FromDescriptors(tensors, mapped, config));

        using T5TextEncoder encoder = new(config);
        Dictionary<string, Tensor> source = new(StringComparer.Ordinal);
        HashSet<Tensor> originals = new(ReferenceEqualityComparer.Instance);
        try
        {
            foreach (SafeTensorDescriptor tensor in tensors.Values)
            {
                Tensor weight = new(tensor.Shape, tensor.DType);
                originals.Add(weight);
                source.Add(tensor.Name, weight);
                weight.AsSpan<byte>().Clear();
                if (tensor.Shape.Rank == 0) weight.AsSpan<float>()[0] = 0.25f;
            }
            encoder.LoadWeights(CheckpointConvertUtils.ApplyFp8ScaledDequant(source));
            Tensor[] copies = encoder.EnumerateWeights().Where(t => !originals.Contains(t)).ToArray();
            Assert.All(copies, t => Assert.Equal(DType.F32, t.DType));
            Assert.Equal(copies.Sum(t => t.ElementCount * sizeof(float)), profile.Retained);
            Assert.Equal(profile.PromptBytes, FastFramesEncoder.PromptClaim(encoder, cpu: false));
            Assert.Equal(profile.PromptBytes + profile.CpuProjectionBytes, FastFramesEncoder.PromptClaim(encoder, cpu: true));
        }
        finally
        {
            originals.UnionWith(encoder.EnumerateWeights());
            foreach (Tensor tensor in originals) tensor.Dispose();
        }
    }

    [Fact]
    public void UnsupportedScaleOrUnrecognizedLayoutDoesNotCertifyTheEncoder()
    {
        T5TextEncoderConfig config = T5TextEncoderConfig.Umt5Xxl;
        Dictionary<string, SafeTensorDescriptor> tensors = Layout(config);
        const string scale = "encoder.block.23.layer.0.SelfAttention.q.scale_weight";
        SafeTensorDescriptor scalar = tensors[scale];
        tensors.Remove(scale);
        Assert.Null(FastFramesEncoder.FromDescriptors(tensors, 1, config));
        tensors[scale] = Descriptor(scale, DType.F32, new TensorShape(config.DModel));
        Assert.Null(FastFramesEncoder.FromDescriptors(tensors, 1, config));
        tensors[scale] = scalar;
        tensors["encoder.embed_tokens.weight"] = tensors["shared.weight"];
        Assert.Null(FastFramesEncoder.FromDescriptors(tensors, 1, config));
        tensors.Remove("encoder.embed_tokens.weight");
        tensors["shared.weight"] = Descriptor("shared.weight", DType.F16, new TensorShape(config.VocabSize - 1, config.DModel));
        Assert.Null(FastFramesEncoder.FromDescriptors(tensors, 1, config));
    }
}
