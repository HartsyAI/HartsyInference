using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The per-tensor output scales an NVFP4 GGUF ships (<c>&lt;name&gt;.scale</c>): folded into the F32 expansion of the weight they scale,
/// carried by a weight that stays packed, or refused when neither can be done exactly.</summary>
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

    private static Tensor Packed(params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.NVFP4);
        t.AsSpan<byte>().Fill(0x21);
        return t;
    }

    [Fact]
    public void ScaleOnAPackedWeight_RidesOnTheTensor_AndTheBytesStayAsTheFileHasThem()
    {
        using Tensor weight = Packed(4, 64);
        byte[] before = weight.AsReadOnlySpan<byte>().ToArray();
        using Tensor scale = F32([0.25f], 1);
        Dictionary<string, Tensor> w = new() { ["blk.0.attn_q.weight"] = weight, ["blk.0.attn_q.scale"] = scale };

        GgufOutputScales scales = GgufOutputScales.Fold(w, []);
        Assert.Equal(1f, weight.Fp8ScaleFactor);
        scales.ApplyToTensors(w);
        scales.EnsureAllApplied();

        Assert.Equal(0.25f, weight.Fp8ScaleFactor);
        Assert.Equal(before, weight.AsReadOnlySpan<byte>().ToArray());
    }

    [Fact]
    public void PerExpertScalesOfAPackedStack_GoToEachViewByItsOwn_ForEveryProjection()
    {
        using Tensor gate = Packed(2, 1, 64);
        using Tensor up = Packed(2, 1, 64);
        using Tensor gateScale = F32([2f, 3f], 2);
        using Tensor upScale = F32([5f, 7f], 2);
        Dictionary<string, Tensor> w = new()
        {
            ["blk.0.ffn_gate_exps.weight"] = gate, ["blk.0.ffn_gate_exps.scale"] = gateScale,
            ["blk.0.ffn_up_exps.weight"] = up, ["blk.0.ffn_up_exps.scale"] = upScale,
        };
        GgufOutputScales scales = GgufOutputScales.Fold(w, []);
        scales.ApplyToTensors(w);
        Dictionary<string, Tensor> views = [];

        StackedExperts.Split(views, gate, "gate.{0}", 2, 1, 64);
        StackedExperts.ScaleViews(views, "gate.{0}", scales.TakeStack("blk.0.ffn_gate_exps.weight", 2)!);
        StackedExperts.Split(views, up, "up.{0}", 2, 1, 64);
        StackedExperts.ScaleViews(views, "up.{0}", scales.TakeStack("blk.0.ffn_up_exps.weight", 2)!);
        scales.EnsureAllApplied();

        Assert.Equal([2f, 3f, 5f, 7f], new[] { views["gate.0"], views["gate.1"], views["up.0"], views["up.1"] }.Select(static t => t.Fp8ScaleFactor));
        Assert.All(views.Values, static view => Assert.Equal(DType.NVFP4, view.DType));
    }

    [Fact]
    public void AStackWhoseScalesWereNeverTaken_IsRefused_AndSoIsAWrongExpertCount()
    {
        using Tensor gate = Packed(2, 1, 64);
        using Tensor gateScale = F32([2f, 3f], 2);
        Dictionary<string, Tensor> w = new() { ["blk.0.ffn_gate_exps.weight"] = gate, ["blk.0.ffn_gate_exps.scale"] = gateScale };
        GgufOutputScales scales = GgufOutputScales.Fold(w, []);
        scales.ApplyToTensors(w);

        NotSupportedException left = Assert.Throws<NotSupportedException>(scales.EnsureAllApplied);
        Assert.Contains("blk.0.ffn_gate_exps.weight", left.Message);
        Assert.Throws<InvalidDataException>(() => scales.TakeStack("blk.0.ffn_gate_exps.weight", 3));
    }
}
