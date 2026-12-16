using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Swin;

namespace HartsyInference.Vision.Tests.Swin;

/// <summary>The shared Swin math against transformers' own <c>SwinLayer</c> and <c>SwinPatchMerging</c> on random weights
/// (<c>tests/python-reference/dump_swin_tiny.py</c>): a 7×9 grid with window 4, so both axes are padded, the shifted block wraps on both and the patch
/// merging pads an odd grid.</summary>
public sealed class SwinOpsTests
{
    private const int Height = 7, Width = 9, Dim = 8, Heads = 2, Window = 4;
    private const float Eps = 1e-5f;

    [Fact]
    public void BlocksAndPatchMerging_MatchTransformers()
    {
        using SafeTensorsLoader fixture = new();
        fixture.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "swin_tiny.safetensors"));
        using IBackend backend = new CpuBackend();
        using SwinWindowLayout regular = new(Height, Width, Window, shift: 0), shifted = new(Height, Width, Window, Window / 2);

        using Tensor first = SwinOps.Block(backend, fixture.GetTensor("input"), Dim, Heads, Window, regular, Eps, Block(fixture, 0));
        using Tensor second = SwinOps.Block(backend, first, Dim, Heads, Window, shifted, Eps, Block(fixture, 1));
        using Tensor merged = SwinOps.PatchMerging(backend, second, Height, Width, Dim, fixture.GetTensor("merging.norm.weight"),
            fixture.GetTensor("merging.norm.bias"), fixture.GetTensor("merging.reduction.weight"), Eps);

        AssertClose(fixture.GetTensor("block0_out"), first);
        AssertClose(fixture.GetTensor("block1_out"), second);
        AssertClose(fixture.GetTensor("merging_out"), merged);
    }

    private static SwinOps.BlockWeights Block(SafeTensorsLoader fixture, int index)
    {
        Tensor Take(string name) => fixture.GetTensor($"block{index}.{name}");
        return new SwinOps.BlockWeights
        {
            LnBeforeW = Take("layernorm_before.weight"), LnBeforeB = Take("layernorm_before.bias"),
            QW = Take("attention.self.query.weight"), QB = Take("attention.self.query.bias"),
            KW = Take("attention.self.key.weight"), KB = Take("attention.self.key.bias"),
            VW = Take("attention.self.value.weight"), VB = Take("attention.self.value.bias"),
            RelBiasTable = Take("attention.self.relative_position_bias_table"),
            OW = Take("attention.output.dense.weight"), OB = Take("attention.output.dense.bias"),
            LnAfterW = Take("layernorm_after.weight"), LnAfterB = Take("layernorm_after.bias"),
            Fc1W = Take("intermediate.dense.weight"), Fc1B = Take("intermediate.dense.bias"),
            Fc2W = Take("output.dense.weight"), Fc2B = Take("output.dense.bias"),
        };
    }

    private static void AssertClose(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        for (int i = 0; i < e.Length; i++) Assert.True(MathF.Abs(e[i] - a[i]) < 2e-5f, $"element {i}: expected {e[i]}, got {a[i]}");
    }
}
