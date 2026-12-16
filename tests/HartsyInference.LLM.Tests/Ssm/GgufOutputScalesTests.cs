using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The per-tensor output scales an NVFP4 GGUF ships (<c>&lt;name&gt;.scale</c>): folded into the F32 expansion of the weight they scale,
/// or refused when that cannot be done exactly.</summary>
public sealed class GgufOutputScalesTests
{
    private static Tensor F32(float[] values, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        values.AsSpan().CopyTo(t.AsSpan<float>());
        return t;
    }

    [Fact]
    public void ScalarScale_MultipliesAWholeWeight_AndLeavesTheScaleOutOfTheDictionary()
    {
        using Tensor weight = F32([1f, 2f, 3f, 4f], 2, 2);
        using Tensor scale = F32([0.5f], 1);
        Dictionary<string, Tensor> w = new() { ["blk.0.attn_q.weight"] = weight, ["blk.0.attn_q.scale"] = scale };

        GgufOutputScales.Fold(w, [weight]);

        Assert.Equal([0.5f, 1f, 1.5f, 2f], weight.AsReadOnlySpan<float>().ToArray());
        Assert.False(w.ContainsKey("blk.0.attn_q.scale"));
    }

    [Fact]
    public void PerExpertScales_MultiplyEachExpertOfAStackByItsOwn_ForEveryProjection()
    {
        using Tensor gate = F32([1f, 1f, 1f, 1f], 2, 1, 2);
        using Tensor up = F32([1f, 1f, 1f, 1f], 2, 1, 2);
        using Tensor gateScale = F32([2f, 3f], 2);
        using Tensor upScale = F32([5f, 7f], 2);
        Dictionary<string, Tensor> w = new()
        {
            ["blk.0.ffn_gate_exps.weight"] = gate, ["blk.0.ffn_gate_exps.scale"] = gateScale,
            ["blk.0.ffn_up_exps.weight"] = up, ["blk.0.ffn_up_exps.scale"] = upScale,
        };

        GgufOutputScales.Fold(w, [gate, up]);

        // Each projection keeps its own scale: gate and up are not folded into one another.
        Assert.Equal([2f, 2f, 3f, 3f], gate.AsReadOnlySpan<float>().ToArray());
        Assert.Equal([5f, 5f, 7f, 7f], up.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void ScalesOfOne_ChangeNothing_EvenForAWeightThatIsNotAnOwnedCopy()
    {
        using Tensor weight = F32([1f, 2f], 1, 2);
        using Tensor scale = F32([1f], 1);
        Dictionary<string, Tensor> w = new() { ["output.weight"] = weight, ["output.scale"] = scale };

        GgufOutputScales.Fold(w, []);

        Assert.Equal([1f, 2f], weight.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void ScaleOtherThanOne_OnAWeightThatIsNotAnExpansion_IsRefusedInsteadOfLoadedWrong()
    {
        using Tensor weight = F32([1f, 2f], 1, 2);
        using Tensor scale = F32([0.5f], 1);
        Dictionary<string, Tensor> w = new() { ["blk.1.ssm_out.weight"] = weight, ["blk.1.ssm_out.scale"] = scale };

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => GgufOutputScales.Fold(w, []));

        Assert.Contains("blk.1.ssm_out.weight", error.Message);
        Assert.Equal([1f, 2f], weight.AsReadOnlySpan<float>().ToArray());
    }

    [Fact]
    public void ScaleWithoutItsWeight_IsRefused_AndAMismatchedCountIsRefused()
    {
        using Tensor scale = F32([0.5f], 1);
        Assert.Throws<InvalidDataException>(() => GgufOutputScales.Fold(new Dictionary<string, Tensor> { ["blk.2.ffn_down.scale"] = scale }, []));

        using Tensor weight = F32([1f, 2f, 3f], 3, 1);
        using Tensor two = F32([2f, 2f], 2);
        Dictionary<string, Tensor> w = new() { ["blk.2.ffn_down.weight"] = weight, ["blk.2.ffn_down.scale"] = two };
        Assert.Throws<InvalidDataException>(() => GgufOutputScales.Fold(w, [weight]));
    }
}
