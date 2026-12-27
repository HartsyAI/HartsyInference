using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>CUDA cast bounds from GGUF dimensions without loading weights or probing a GPU.</summary>
public sealed class WeightCastProfileTests
{
    private const long MiB = 1L << 20;

    [Fact]
    public void LlamaTrunkMatchesMeasuredCastsAndLeavesTheTiedHeadOnTheLogitsStage()
    {
        List<TextTensorInfo> tensors = [new("token_embd.weight", DType.Q8_0, 128256L * 2048)];
        for (int layer = 0; layer < 16; layer++)
        {
            Add("attn_q", 2048);
            Add("attn_k", 512);
            Add("attn_v", 512);
            Add("attn_output", 2048);
            Add("ffn_gate", 8192);
            Add("ffn_up", 8192);
            Add("ffn_down", 8192);

            void Add(string key, int width) => tensors.Add(new($"blk.{layer}.{key}.weight", DType.Q8_0, 2048L * width));
        }
        WeightCastProfile casts = Generic(tensors, layers: 16);
        Assert.All(casts.Layers, bytes => Assert.Equal(116 * MiB, bytes));
        Assert.Equal(1856 * MiB, casts.Layers.Sum());
        Assert.Equal(501 * MiB, casts.Head);
        Assert.Equal(casts.Head, casts.Largest);
        Assert.Equal((1856 + 501) * MiB, casts.Total);
        Assert.Equal(0, casts.LargestAlwaysTransient);
        Assert.Equal(casts.Total, Generic(tensors, layers: 16, redundant: true).Total);
    }

    [Fact]
    public void GenericProjectionFusionsUseMatchingTypesAndIgnoreWidenedAndHostOnlyWeights()
    {
        const long matrix = 256 * 256;
        TextTensorInfo[] tensors =
        [
            new("token_embd.weight", DType.Q4_K, 12 * matrix),
            new("position_embd.weight", DType.Q4_K, 12 * matrix),
            new("output.weight", DType.Q4_K, matrix),
            new("blk.0.attn_k.weight", DType.Q4_K, matrix),
            new("blk.0.attn_v.weight", DType.Q4_K, matrix),
            new("blk.0.attn_q.weight", DType.Q4_K, matrix),
            new("blk.0.attn_norm.weight", DType.Q4_K, 12 * matrix),
            new("blk.0.attn_output.weight", DType.Q4_1, 12 * matrix),
            new("blk.1.ffn_gate.weight", DType.Q6_K, 2 * matrix),
            new("blk.1.ffn_up.weight", DType.Q5_K, 2 * matrix),
        ];
        WeightCastProfile mixed = Generic(tensors, layers: 2);
        Assert.Equal(2 * matrix, mixed.Head);
        Assert.Equal(6 * matrix, mixed.Layers[0]);
        Assert.Equal(8 * matrix, mixed.Layers[1]);
        Assert.Equal(6 * matrix, mixed.Largest);
        tensors[^1] = tensors[^1] with { DType = DType.Q6_K };
        WeightCastProfile fused = Generic(tensors, layers: 2);
        Assert.Equal(mixed.Total, fused.Total);
        Assert.Equal(8 * matrix, fused.Largest);
    }

    [Fact]
    public void HybridCastsUseUntiledTypeAndTrunkOnly()
    {
        const long matrix = 256 * 256;
        GgufTensorDescriptor[] tensors =
        [
            Tensor("blk.0.ssm_out.weight", 256, 1024),
            Tensor("blk.0.ffn_gate.weight", 256, 256),
            Tensor("blk.0.ffn_up.weight", 256, 256),
            Tensor("blk.0.ssm_conv1d.weight", 256, 256),
            Tensor("blk.1.attn_q.weight", 256, 1024),
            Tensor("blk.1.ffn_gate_exps.weight", 256, 256, 8),
            Tensor("token_embd.weight", 256, 256),
        ];
        HybridMemoryProfile Read(string backend, bool untile) => HybridMemoryProfile.Measure(tensors,
            new BackendCapabilities { Name = backend, SupportsQuantized = true }, untile, 0, 0, 0, 1024, trunkLayers: 1);
        WeightCastProfile casts = Assert.IsType<WeightCastProfile>(Read("CUDA (test)", true).WeightCasts);
        Assert.Equal(4 * matrix, Assert.Single(casts.Layers));
        Assert.Equal(2 * matrix, casts.Head);
        Assert.Equal(2 * matrix, casts.Largest);
        Assert.Equal(14 * matrix, Read("cuda", false).WeightCasts!.Total);
        WeightCastProfile vk = Assert.IsType<WeightCastProfile>(Read("Vulkan", true).WeightCasts);
        Assert.Equal(16 * matrix, vk.Total); // Untiled ssm_out widened from F16 to F32.
        Assert.Equal(6 * matrix, vk.LargestAlwaysTransient);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void VulkanUsesPackedSingleRowLogitsForTiedAndSeparateHeads(bool tied)
    {
        BackendCapabilities vk = new()
        {
            Name = "Vulkan (test)", SupportsQuantized = true, SupportsF16 = true,
            QuantizedTypes = new HashSet<DType> { DType.Q4_K },
        };
        List<GgufTensorDescriptor> tensors = [Tensor("token_embd.weight", 5120, 248320)];
        if (!tied) tensors.Add(Tensor("output.weight", 5120, 248320));
        HybridMemoryProfile Profile() => HybridMemoryProfile.Measure(tensors, vk, false, 0, 0, 0, 8192, vulkanF16Gemm: true);
        HybridMemoryProfile direct = Profile();
        Assert.Equal(0, direct.WeightCasts!.Largest);
        Assert.Equal(DType.Q4_K.ComputeByteCount(5120L * 248320), direct.DeviceWeights);
        tensors.Add(Tensor("blk.0.attn_q.weight", 5120, 5120));
        Assert.Equal(5120L * 5120 * 2, Profile().WeightCasts!.Largest);
        tensors[tied ? 0 : 1] = Tensor(tied ? "token_embd.weight" : "output.weight", 5121, 248320);
        Assert.Equal(5121L * 248320 * 2, Profile().WeightCasts!.Largest);
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public void VulkanScaledLogitsReserveTheCastRegardlessOfDescriptorOrder(bool tied, bool scaleFirst)
    {
        BackendCapabilities vk = new()
        {
            Name = "Vulkan (test)", SupportsQuantized = true, SupportsF16 = true,
            QuantizedTypes = new HashSet<DType> { DType.Q4_K },
        };
        List<GgufTensorDescriptor> tensors = [Tensor("token_embd.weight", 5120, 248320)];
        if (!tied) tensors.Add(Tensor("output.weight", 5120, 248320));
        tensors.Insert(scaleFirst ? 0 : tensors.Count, new GgufTensorDescriptor
        {
            Name = tied ? "token_embd.scale" : "output.scale", Shape = new TensorShape(1),
            DType = DType.F32, GgufTypeId = 0, RelativeOffset = 0,
        });
        HybridMemoryProfile profile = HybridMemoryProfile.Measure(tensors, vk, false, 0, 0, 0, 8192, vulkanF16Gemm: true);
        Assert.Equal(5120L * 248320 * 2, profile.WeightCasts!.Largest);
        Assert.Equal(DType.Q4_K.ComputeByteCount(5120L * 248320), profile.DeviceWeights);
    }

    [Theory]
    [InlineData(true, 6, 2)]
    [InlineData(false, 8, 6)]
    public void VulkanCountsBothBfloatDestinationsAndOnePackedView(bool f16, long retained, long temporary)
    {
        WeightCastProfile.Builder builder = new(1, false, false) { VulkanF16Gemm = f16 };
        builder.Add("blk.0.ffn_gate.weight", DType.BF16, 256);
        builder.Add("blk.0.ffn_up.weight", DType.F16, 256);
        builder.Add("blk.0.ffn_gate_up_exps.weight", DType.Q4_K, 256 * 2 * 8, 8);
        WeightCastProfile profile = builder.Build();
        Assert.Equal(retained * 256, profile.Total);
        Assert.Equal(temporary * 256, profile.LargestAlwaysTransient);
        Assert.Equal(6 * 256, profile.Largest);
    }

    [Theory]
    [InlineData(4, false, 1)]
    [InlineData(8, true, 1)]
    [InlineData(8, false, 2)]
    public void ExpertViewsAndGroupedStacksHaveDistinctCacheKeys(int count, bool biased, int copies)
    {
        const long matrix = 256 * 256;
        List<TextTensorInfo> tensors = [];
        foreach (string part in new[] { "gate", "up", "down" })
            tensors.Add(new($"blk.0.ffn_{part}_exps.weight", DType.Q4_K, count * matrix));
        if (biased) tensors.Add(new("blk.0.exp_probs_b.bias", DType.F32, count));
        WeightCastProfile casts = Generic(tensors, 1, experts: count);
        Assert.Equal(3 * count * matrix * sizeof(ushort) * copies, casts.Total);
        Assert.Equal(matrix * sizeof(ushort), casts.Largest);
    }

    [Fact]
    public void FusedGgufExpertStacksAreSplitIntoViewsBeforeProjection()
    {
        const long matrix = 256 * 256;
        WeightCastProfile casts = Generic([
            new("blk.0.ffn_gate_up_exps.weight", DType.Q4_K, 16 * matrix),
            new("blk.0.ffn_down_exps.weight", DType.Q5_K, 8 * matrix),
        ], 1, experts: 8);
        Assert.Equal(2 * 3 * 8 * matrix * sizeof(ushort), casts.Total);
        Assert.Equal(matrix * sizeof(ushort), casts.Largest);
    }

    [Fact]
    public void HighPrecisionBfloatCastsAreTransientEvenWithCaching()
    {
        WeightCastProfile.Builder builder = new(1, fuse: true, grouped: false) { HighPrecisionGemm = true };
        builder.Add("blk.0.ffn_gate.weight", DType.BF16, 256);
        builder.Add("blk.0.ffn_up.weight", DType.BF16, 256);
        builder.Add("output.weight", DType.Q4_K, 4096);
        WeightCastProfile casts = builder.Build();
        Assert.Equal(8192, casts.Total);
        Assert.Equal(8192, casts.Largest);
        Assert.Equal(2048, casts.LargestAlwaysTransient);
    }

    [Fact]
    public void CastTotalsCannotWrap()
    {
        WeightCastProfile overflow = new([long.MaxValue], 1, 0);
        Assert.Throws<OverflowException>(() => overflow.Total);
    }

    private static WeightCastProfile Generic(IReadOnlyCollection<TextTensorInfo> tensors, int layers, bool redundant = false, int experts = 0)
    {
        TextPlacementDemand demand = TextPlacementDemandReader.FromHeader(tensors, key => key switch
        {
            "block_count" => layers,
            "expert_count" => experts,
            "embedding_length" => 2048,
            _ => null,
        }, 8192, redundant, kvF16: false, architecture: "llama");
        return Assert.IsType<WeightCastProfile>(demand.WeightCasts);
    }

    private static GgufTensorDescriptor Tensor(string name, params long[] shape) => new()
    {
        Name = name, Shape = new TensorShape(shape), DType = DType.Q4_K, GgufTypeId = 0, RelativeOffset = 0,
    };
}
