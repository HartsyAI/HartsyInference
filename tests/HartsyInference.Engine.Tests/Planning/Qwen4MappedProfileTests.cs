using HartsyInference.Core.Backends.Gpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class Qwen4MappedProfileTests
{
    private const int Layers = 8;
    private const int Hidden = 2048;
    private const int Experts = 256;
    private const long Chunk = MappedUploadStaging.DefaultChunkBytes;

    [Fact]
    public void KeepsConversionsAndStagingButOnlyTwoLayersOfMappedExperts()
    {
        GgufMetadata metadata = Header();
        GgufTensorDescriptor[] tensors = Trunk();
        long resident = (long)Math.Ceiling(TextService.Qwen4HostRamBytes(tensors, out _, out double converted, metadata));
        long host = Qwen4MappedProfile.RequiredBytes(tensors, metadata, 1, 8192, out long window, out long extraCommit);
        if (Environment.SystemPageSize != 4096)
        {
            Assert.Equal(resident, host);
            Assert.Equal(0, window);
            return;
        }
        long projection = DType.Q4_K.ComputeByteCount((long)Hidden * 512 * Experts);
        Assert.InRange(host, 1L, resident - 1);
        Assert.Equal((long)converted + Chunk + window, host);
        Assert.True(converted > 0);
        // Both the dense upload chunk and each expert stack can straddle a page boundary.
        Assert.Equal(Chunk + 4096 + 6 * (projection + 4096), host - (long)converted - extraCommit);
        Assert.True(extraCommit >= Chunk + 8192L * Hidden * sizeof(float));
    }

    [Fact]
    public void ColdRowsMayStraddlePagesAndOneLongPromptOutlivesItsPasses()
    {
        if (Environment.SystemPageSize != 4096) return;
        GgufMetadata metadata = Header();
        GgufTensorDescriptor[] tensors = Trunk(experts: 8);
        long shortRun = Qwen4MappedProfile.RequiredBytes(tensors, Header(experts: 8), 1, 1024, out long run, out long extra);
        long longer = Qwen4MappedProfile.RequiredBytes(tensors, Header(experts: 8), 1, 2048, out long run2, out long extra2);
        long delta = 1024L * 16 * 2 * 4096;
        Assert.Equal(delta, longer - shortRun - (extra2 - extra));
        Assert.Equal(longer - shortRun, run2 - run);
        long full = Qwen4MappedProfile.RequiredBytes(Trunk(), metadata, 1, 8192, out _, out long commit);
        long more = Qwen4MappedProfile.RequiredBytes(Trunk(), metadata, 1, 16384, out _, out long moreCommit);
        Assert.Equal(8192L * Hidden * sizeof(float), more - full);
        Assert.Equal(more - full, moreCommit - commit);
    }

    [Fact]
    public void IncompleteOrUnprovenLayoutKeepsTheResidentGuard()
    {
        GgufMetadata metadata = Header();
        GgufTensorDescriptor[] tensors = Trunk();
        AssertResident(tensors, metadata, 2);
        AssertResident(tensors, Header(experts: 128));
        AssertResident(tensors, Header(architecture: "clef2"));
        AssertResident(tensors, Header(perOrder: 0));
        AssertResident(tensors.Skip(1), metadata);
        AssertResident(tensors.Where(t => t.Name != "blk.2.ffn_up_exps.weight"), metadata);
        AssertResident(tensors.Append(tensors[^1]), metadata);
        AssertResident(tensors.Skip(1).Append(Descriptor("per_layer_token_embd.weight", DType.F32, 128, 160003584)), metadata);
        tensors[^1] = Descriptor("blk.7.ffn_down_exps.weight", DType.F16, 512, Hidden, Experts);
        AssertResident(tensors, metadata);
    }

    private static void AssertResident(IEnumerable<GgufTensorDescriptor> trunk, GgufMetadata metadata, int devices = 1)
    {
        long expected = (long)Math.Ceiling(TextService.Qwen4HostRamBytes(trunk, out _, out _, metadata));
        Assert.Equal(expected, Qwen4MappedProfile.RequiredBytes(trunk, metadata, devices, 8192, out long window, out long extra));
        Assert.Equal(0, window);
        Assert.Equal(0, extra);
    }

    private static GgufTensorDescriptor[] Trunk(int experts = Experts)
    {
        List<GgufTensorDescriptor> tensors =
        [
            Descriptor("per_layer_token_embd.weight", DType.IQ4_NL, 128, 160003584),
            Descriptor("token_embd.weight", DType.Q8_0, Hidden, 248320),
            Descriptor("output.weight", DType.Q8_0, Hidden, 248320),
        ];
        for (int i = 0; i < Layers; i++)
        {
            tensors.Add(Descriptor($"blk.{i}.attn_qkv_gate.weight", DType.Q8_0, Hidden, 12288));
            tensors.Add(Descriptor($"blk.{i}.ffn_gate_exps.weight", DType.Q4_K, Hidden, 512, experts));
            tensors.Add(Descriptor($"blk.{i}.ffn_up_exps.weight", DType.Q4_K, Hidden, 512, experts));
            tensors.Add(Descriptor($"blk.{i}.ffn_down_exps.weight", DType.Q4_K, 512, Hidden, experts));
        }
        return [.. tensors];
    }

    private static GgufTensorDescriptor Descriptor(string name, DType type, params long[] shape) =>
        new() { Name = name, Shape = new TensorShape(shape), DType = type, RelativeOffset = 0, GgufTypeId = 0 };

    private static GgufMetadata Header(int experts = Experts, int perOrder = 8, string architecture = "qwen4exp")
    {
        string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");
        try
        {
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", architecture);
                writer.SetMetadata("qwen4exp.block_count", Layers);
                writer.SetMetadata("qwen4exp.embedding_length", Hidden);
                writer.SetMetadata("qwen4exp.expert_count", experts);
                writer.SetMetadata("qwen4exp.expert_used_count", 8);
                writer.SetMetadata("qwen4exp.expert_feed_forward_length", 512);
                writer.SetMetadata("qwen4exp.attention.recurrent_layers", Enumerable.Repeat(true, Layers).ToArray());
                writer.SetMetadata("qwen4exp.ssm.inner_size", 4096);
                writer.SetMetadata("qwen4exp.ssm.group_count", 16);
                writer.SetMetadata("qwen4exp.ssm.time_step_rank", 32);
                writer.SetMetadata("qwen4exp.ssm.state_size", 128);
                writer.SetMetadata("qwen4exp.ssm.conv_kernel", 4);
                writer.SetMetadata("qwen4exp.ple.layers", new int[] { 0 });
                writer.SetMetadata("qwen4exp.ple.ngram_size", 3);
                writer.SetMetadata("qwen4exp.ple.heads_per_ngram", perOrder);
                writer.Flush();
            }
            using GgufLoader header = new();
            header.Load(path);
            return header.Metadata;
        }
        finally
        {
            File.Delete(path);
        }
    }
}
