using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class Qwen4TensorLayoutTests
{
    private static GgufTensorDescriptor TensorOf(string name, DType type, params long[] shape) =>
        new() { Name = name, Shape = new TensorShape(shape), DType = type, RelativeOffset = 0, GgufTypeId = 0 };

    private static GgufMetadata Metadata(int keyHeads)
    {
        string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");
        try
        {
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", "qwen4exp");
                writer.SetMetadata("qwen4exp.embedding_length", 256u);
                writer.SetMetadata("qwen4exp.ssm.inner_size", 256u);
                writer.SetMetadata("qwen4exp.ssm.time_step_rank", 4u);
                writer.SetMetadata("qwen4exp.ssm.group_count", (uint)keyHeads);
                writer.Flush();
            }
            using GgufLoader probe = new();
            probe.Load(path);
            return probe.Metadata;
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void SingleAndSplitPriceTheSameMatricesWithoutGenericProjectionCopies(int keyHeads)
    {
        GgufMetadata metadata = Metadata(keyHeads);
        GgufTensorDescriptor[] descriptors =
        [
            TensorOf("blk.0.ssm_out.weight", DType.Q4_K, 256, 256),
            TensorOf("blk.0.ssm_beta_alpha.weight", DType.BF16, 256, 8),
            TensorOf("blk.1.attn_q.weight", DType.F16, 256, 256),
            TensorOf("blk.1.attn_k.weight", DType.Q8_0, 256, 128),
            TensorOf("blk.1.attn_v.weight", DType.Q8_0, 256, 128),
            TensorOf("blk.1.indexer.q_proj.weight", DType.F16, 256, 64),
            TensorOf("output_hc_up.weight", DType.BF16, 256, 16),
        ];
        (long[] dense, long[] experts, long head) = TextService.Qwen4ByteSplit(descriptors, 2, metadata);
        Assert.Equal(0, experts.Sum());
        long output = keyHeads == 4 ? DType.Q4_K.ComputeByteCount(256 * 256) : 256L * 256 * sizeof(ushort);
        Assert.Equal(output + 256 * 8 * sizeof(float), dense[0]);
        Assert.Equal(256L * 256 * sizeof(ushort) + 2 * DType.Q8_0.ComputeByteCount(256 * 128) + 256 * 64 * sizeof(float), dense[1]);
        Assert.Equal(256L * 16 * sizeof(float), head);
        TextTensorInfo[] tensors = [.. descriptors.Select(d => new TextTensorInfo(d.Name, d.DType, d.Shape.ElementCount))];
        long? Read(string key) => key == "block_count" ? 2 : metadata.ContainsKey("qwen4exp." + key) ? metadata.GetInteger("qwen4exp." + key) : null;
        foreach (bool redundant in new[] { false, true })
        {
            TextPlacementDemand demand = TextPlacementDemandReader.FromHeader(tensors, Read, 8192, redundant, kvF16: false, architecture: "qwen4exp");
            Assert.Equal(head + dense.Sum(), demand.DenseBytes);
        }
    }

    [Theory]
    [InlineData("ffn_gate_inp.weight", 8)]
    [InlineData("ffn_gate_inp_shexp.weight", 1)]
    public void RouterCopiesAreF32ParametersAndUseOneDeviceMatrix(string suffix, int rows)
    {
        Qwen4TensorLayout layout = default;
        long bytes = 256L * rows * sizeof(float);
        foreach (DType type in new[] { DType.F32, DType.F16, DType.BF16, DType.Q8_0 })
        {
            GgufTensorDescriptor gate = TensorOf("blk.0." + suffix, type, 256, rows);
            long copy = type == DType.F32 ? 0 : bytes;
            Assert.Equal(new Qwen4TensorStorage(bytes, Parameters: copy), layout.Measure(gate));
            (long[] dense, long[] experts, _) = TextService.Qwen4ByteSplit([gate], 1, Metadata(2));
            Assert.Equal(bytes, dense[0]);
            Assert.Equal(0, experts[0]);
            TextService.Qwen4HostRamBytes([gate], out _, out double expanded, Metadata(2));
            Assert.Equal((double)copy, expanded);
        }
    }

    [Fact]
    public void PackedColumnsRequireTheKnobAndAlignedValueHeads()
    {
        Qwen4TensorLayout layout = new(256, 256, 2, 4, KeepQ8: true);
        TextTensorInfo matrix = new("blk.0.ssm_out.weight", DType.Q8_0, 256 * 256);
        long stored = DType.Q8_0.ComputeByteCount(matrix.Elements);
        Assert.Equal(new Qwen4TensorStorage(stored, stored), layout.Measure(matrix));
        Qwen4TensorStorage cast = new(2 * matrix.Elements, 2 * matrix.Elements, Temporary: 8 * matrix.Elements);
        Assert.Equal(cast, (layout with { KeepQ8 = false }).Measure(matrix));
        Assert.Equal(cast, (layout with { ValueHeads = 16 }).Measure(matrix));
        Assert.Equal(new Qwen4TensorStorage(stored), (layout with { KeyHeads = 4 }).Measure(matrix));
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void HostPeakIncludesUntiledCopiesAndOneLiveConversionButNoWholeEmbedding(int keyHeads)
    {
        GgufTensorDescriptor[] tensors =
        [
            TensorOf("token_embd.weight", DType.Q8_0, 256, 65536),
            TensorOf("per_layer_token_embd.weight", DType.Q4_K, 256, 65536),
            TensorOf("blk.0.attn_qkv_gate.weight", DType.Q8_0, 256, 512 + 2 * keyHeads * 64),
            TensorOf("blk.0.ssm_out.weight", DType.Q4_K, 256, 256),
            TensorOf("blk.1.ssm_out.weight", DType.Q4_K, 256, 256),
        ];
        TextService.Qwen4HostRamBytes(tensors, out double mapped, out double extra, Metadata(keyHeads));
        Assert.Equal(tensors.Sum(t => Tensor.ComputeByteSize(t.Shape, t.DType)), (long)mapped);
        long reordered = DType.Q8_0.ComputeByteCount(256 * 512) + 2L * 256 * 256 * sizeof(ushort);
        long temporary = 2L * 256 * 256 * sizeof(float);
        Assert.Equal(keyHeads == 4 ? 0L : reordered + temporary, (long)extra);
    }
}
