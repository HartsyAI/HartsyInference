using System.Globalization;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>Splits a MoE layer's stacked expert tensors into the per-expert <c>[out, in]</c> weights
/// <see cref="MoeFeedForward.LoadWeights"/> reads. Each expert is a zero-copy row view that roots its source
/// (<see cref="Tensor.SliceRows"/>), so splitting never duplicates the weights and a source the caller owns outlives
/// the views. Rows are contiguous in float and block-quantized layouts alike, so the split is dtype-agnostic.</summary>
/// <remarks>When the stack carries <see cref="Tensor.QuantInfo"/> (per-row scales), each view takes its own rows of it through
/// <see cref="QuantWeightInfo.SliceRows"/>, so gate and up keep aligned scales. The layout logic does not depend on the quantisation.</remarks>
public static class StackedExperts
{
    /// <summary>Splits <paramref name="stacked"/> (<c>[E, outDim, inDim]</c>, or already flattened to <c>[E·outDim, inDim]</c>)
    /// into <paramref name="experts"/> views stored under <paramref name="targetFormat"/>, whose <c>{0}</c> is the expert index.</summary>
    public static void Split(IDictionary<string, Tensor> destination, Tensor stacked, string targetFormat, int experts, int outDim, int inDim)
        => SplitCore(destination, stacked, targetFormat, experts, outDim, inDim, null);

    /// <summary>A private CPU conversion and its aliases in disposal order. The caller must own the source.</summary>
    internal sealed record CpuStack(Tensor[] Views, Tensor Flat, Tensor Source)
    {
        internal void Release()
        {
            foreach (Tensor view in Views) view.Dispose();
            Flat.Dispose();
            Source.Dispose();
        }
    }

    internal static void SplitCore(IDictionary<string, Tensor> destination, Tensor stacked, string targetFormat, int experts,
        int outDim, int inDim, List<CpuStack>? conversions)
    {
        Tensor flat = Flatten(stacked, experts, outDim, inDim);
        Tensor[]? views = conversions is null ? null : new Tensor[experts];
        for (int x = 0; x < experts; x++)
        {
            string name = Name(targetFormat, x);
            Tensor view = View(flat, (long)x * outDim, outDim, name);
            destination[name] = view;
            if (views is not null) views[x] = view;
        }
        if (views is not null) conversions!.Add(new CpuStack(views, flat, stacked));
    }

    /// <summary>Splits a fused gate+up stack (<c>[E, 2·inter, inDim]</c>, each expert's gate rows then its up rows, as ggml's
    /// <c>gate_up_exps</c> and Hugging Face's <c>experts.gate_up_proj</c> store them) into per-expert gate and up views.</summary>
    public static void SplitGateUp(IDictionary<string, Tensor> destination, Tensor stacked, string gateFormat, string upFormat,
        int experts, int inter, int inDim)
    {
        Tensor flat = Flatten(stacked, experts, 2 * inter, inDim);
        for (int x = 0; x < experts; x++)
        {
            string gate = Name(gateFormat, x), up = Name(upFormat, x);
            destination[gate] = View(flat, (long)x * 2 * inter, inter, gate);
            destination[up] = View(flat, (long)x * 2 * inter + inter, inter, up);
        }
    }

    /// <summary>Multiplies every value of expert <c>x</c> in the F32 stack <paramref name="stackedF32"/> (<c>[E, out, in]</c> or flattened) by
    /// <c>scales[x]</c>, in place. A projection's output scale is exact as a weight scale because it multiplies the matmul's result.</summary>
    public static unsafe void ScaleExperts(Tensor stackedF32, ReadOnlySpan<float> scales, int experts)
    {
        ArgumentNullException.ThrowIfNull(stackedF32);
        if (stackedF32.DType != DType.F32) throw new ArgumentException($"The stack must be F32, it is {stackedF32.DType.Name}.", nameof(stackedF32));
        if (scales.Length != experts || stackedF32.ElementCount % experts != 0)
            throw new ArgumentException($"{scales.Length} scales do not fit a stack of {experts} experts and {stackedF32.ElementCount} values.", nameof(scales));
        long perExpert = stackedF32.ElementCount / experts;
        float* data = (float*)stackedF32.DataPointer;
        for (int x = 0; x < experts; x++)
        {
            float scale = scales[x];
            for (long i = 0; i < perExpert; i++) data[x * perExpert + i] *= scale;
        }
    }

    /// <summary>Multiplies the <see cref="Tensor.Fp8ScaleFactor"/> of expert <c>x</c>'s view, named by <paramref name="targetFormat"/>, by <c>scales[x]</c>: the
    /// scale of a packed expert, which the matmul applies to its product instead of to the packed values.</summary>
    public static void ScaleViews(IDictionary<string, Tensor> views, string targetFormat, ReadOnlySpan<float> scales)
    {
        ArgumentNullException.ThrowIfNull(views);
        for (int x = 0; x < scales.Length; x++)
        {
            views[Name(targetFormat, x)].Fp8ScaleFactor *= scales[x];
        }
    }

    /// <summary>A row view of <paramref name="flat"/>, carrying the matching rows of its per-row quantisation scales.</summary>
    private static Tensor View(Tensor flat, long firstRow, int rows, string name)
    {
        Tensor view = flat.SliceRows(firstRow, rows);
        view.QuantInfo = flat.QuantInfo?.SliceRows(firstRow, rows, name);
        return view;
    }

    private static Tensor Flatten(Tensor stacked, int experts, int outDim, int inDim)
    {
        ArgumentNullException.ThrowIfNull(stacked);
        if (stacked.Shape.ElementCount != (long)experts * outDim * inDim)
        {
            throw new InvalidDataException(
                $"A stacked expert tensor of shape {stacked.Shape} does not hold {experts} experts of [{outDim}, {inDim}].");
        }
        return stacked.Shape.Rank == 2 && stacked.Shape[0] == (long)experts * outDim
            ? stacked : stacked.Reshape(new TensorShape((long)experts * outDim, inDim));
    }

    private static string Name(string format, int expert) => format.Replace("{0}", expert.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);
}
