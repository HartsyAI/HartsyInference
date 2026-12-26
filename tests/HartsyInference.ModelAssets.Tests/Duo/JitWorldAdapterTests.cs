using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.PyTorch;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Duo;

public sealed class JitWorldAdapterTests
{
    [Theory]
    [InlineData("blocks.0.attn.qkv_proj.q_proj", "blocks.0.attn.qkv_proj.weight", 0, 3, 5376, 7168)]
    [InlineData("blocks.49.attn.qkv_proj.k_proj", "blocks.49.attn.qkv_proj.weight", 1, 3, 5376, 7168)]
    [InlineData("token_refiner.blocks.0.attn.qkv_proj.v_proj", "token_refiner.blocks.0.attn.qkv_proj.weight", 2, 3, 5376, 7168)]
    [InlineData("blocks.10.attn.out_proj", "blocks.10.attn.out_proj.weight", 0, 1, 7168, 5376)]
    [InlineData("token_refiner.blocks.1.mlp.fc1", "token_refiner.blocks.1.mlp.fc1.weight", 0, 1, 5376, 28672)]
    [InlineData("blocks.5.mlp.fc2", "blocks.5.mlp.fc2.weight", 0, 1, 14336, 5376)]
    public void NativeProjectionsPreserveTheH3RowOrder(string module, string key, int slot, int slots, int input, int output)
    {
        Assert.True(DuoLoraKeyMap.TryMap(module, out DuoLoraTarget target));
        Assert.Equal(new DuoLoraTarget(key, slot, slots, false), target);
        DuoLoraSource.ValidateJitWorldMatrix(target, true, Matrix(module, 128, input));
        DuoLoraSource.ValidateJitWorldMatrix(target, false, Matrix(module, output, 128));
        Assert.Throws<InvalidDataException>(() => DuoLoraSource.ValidateJitWorldMatrix(target, true, Matrix(module, 127, input)));
        Assert.Throws<InvalidDataException>(() => DuoLoraSource.ValidateJitWorldMatrix(target, false, Matrix(module, output + 1, 128)));
    }

    [Theory]
    [InlineData("blocks.50.attn.qkv_proj.q_proj")]
    [InlineData("token_refiner.blocks.2.mlp.fc1")]
    [InlineData("blocks.01.mlp.fc1")]
    [InlineData("blocks.1.attn.qkv_proj")]
    [InlineData("blocks.-1.attn.out_proj")]
    [InlineData("blocks.0.attn.to_q")]
    [InlineData("transformer_blocks.0.attn.to_q")]
    public void NativeReaderRejectsAliasesAndUnknownModules(string module)
        => Assert.False(DuoLoraKeyMap.TryMapNative(module, out _));

    [DuoRealWeightsFact("HARTSY_JIT_WORLD_DIR")]
    public void OriginalStudent_IndexesAllModulesAndReadsTheFirstRefinerQuery()
    {
        string folder = Environment.GetEnvironmentVariable("HARTSY_JIT_WORLD_DIR")!;
        using DuoLoraSource source = DuoLoraSource.FromJitWorld(Path.Combine(folder, "lora.pt"));
        Assert.Equal(312, source.Modules.Count);
        Assert.Equal(624, source.Describe().Count());
        (Tensor a, Tensor b) = source.Read("token_refiner.blocks.0.attn.qkv_proj.q_proj");
        using (a)
        using (b)
        {
            Assert.Equal(DType.F32, a.DType);
            Assert.Equal(DType.F32, b.DType);
            Assert.Equal(-0.00096893310546875f, a.AsReadOnlySpan<float>()[0]);
            Assert.Equal(0.0140380859375f, b.AsReadOnlySpan<float>()[0]);
        }
    }

    private static PytorchTensorDescriptor Matrix(string name, int rows, int columns)
        => new() { Name = name, DType = DType.BF16, Shape = new TensorShape(rows, columns) };
}
