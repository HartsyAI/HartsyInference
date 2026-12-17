using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Attention;

/// <summary>Formats narrower than F32 an attention kernel may store operands in and multiply with.</summary>
[Flags]
public enum AttentionFormats
{
    /// <summary>F32 only.</summary>
    None = 0,

    /// <summary>TF32 tensor-core multiply of F32 operands.</summary>
    Tf32 = 1,

    /// <summary>BF16 storage and multiply.</summary>
    Bf16 = 2,

    /// <summary>F16 storage and multiply.</summary>
    F16 = 4,

    /// <summary>INT8 quantization with per-row or finer scales (and, for K, smoothing).</summary>
    Int8 = 8,

    /// <summary>FP8 E4M3 storage and multiply.</summary>
    Fp8 = 16,
}

/// <summary>The approximations a call permits and the bounds that make them safe (docs/ATTENTION_CONTRACT.md §5).</summary>
/// <remarks>Independent permissions, not a ladder: F32 storage and arithmetic are always allowed and everything else
/// must be granted. A bound of 0 means unknown, and an unknown bound grants nothing.</remarks>
public readonly record struct AttentionNumerics
{
    /// <summary>Formats Q and K may be stored in for the QKᵀ multiply.</summary>
    public AttentionFormats QueryKey { get; init; }

    /// <summary>Formats P and V may be stored in for the PV multiply.</summary>
    public AttentionFormats ProbValue { get; init; }

    /// <summary>Accumulation or softmax below F32 is permitted.</summary>
    public bool LowPrecisionAccumulate { get; init; }

    /// <summary>Clipping an out-of-range value to a narrower format's maximum is permitted (an approximation, not a fix).</summary>
    public bool Saturation { get; init; }

    /// <summary>The softmax may use a fast (hardware) exponential in place of the accurate F32 one; storage, multiply and accumulation stay
    /// F32. A caller that has measured such a kernel against its model grants it; every other call keeps the accurate exponential.</summary>
    public bool FastExp { get; init; }

    /// <summary>Bitwise run-to-run reproducibility on one device and build is required.</summary>
    public bool Deterministic { get; init; }

    /// <summary>Bound on <c>|α·q·k|</c> derived from the model's geometry; 0 = unknown.</summary>
    public float ScoreBound { get; init; }

    /// <summary>Bound on any Q or K element; 0 = unknown.</summary>
    public float QueryKeyBound { get; init; }

    /// <summary>Bound on any V element; 0 = unknown.</summary>
    public float ValueBound { get; init; }

    /// <summary>A legacy entry point's <c>allowF16</c>: an assertion, not a derived bound. Only route-pinned calls honour it.</summary>
    public bool LegacyAssertedBounded { get; init; }

    /// <summary>Multiply formats the call refuses outright: a row that would use one is excluded, whatever the call grants or
    /// asserts.</summary>
    public AttentionFormats Refused { get; init; }

    /// <summary>F32 everywhere: no TF32, no narrowing, no saturation, no quantization.</summary>
    public static AttentionNumerics Exact => default;

    /// <summary>Q, K, P and V may be stored and multiplied in BF16; scores, softmax and accumulation stay F32. BF16 keeps F32's
    /// range, so this is a precision permission, not a range one.</summary>
    public static AttentionNumerics Bf16Storage => new() { QueryKey = AttentionFormats.Bf16, ProbValue = AttentionFormats.Bf16 };

    /// <summary>Q, K, P and V may be stored and multiplied in F16, with values past its range clipped to it; scores, softmax and
    /// accumulation stay F32. A model whose Q, K and V have been measured to stay inside F16's range grants it.</summary>
    public static AttentionNumerics F16Saturating => new() { QueryKey = AttentionFormats.F16, ProbValue = AttentionFormats.F16, Saturation = true };

    /// <summary>The permissions a legacy entry point's <c>allowF16</c> carried.</summary>
    public static AttentionNumerics FromLegacy(bool allowF16) => new() { LegacyAssertedBounded = allowF16 };

    /// <summary>The demand of a model whose values exceed F16's range: F32 storage always, BF16 when <paramref name="bf16Storage"/>
    /// grants it, and F16, INT8 and FP8 refused outright, whatever the call asserts or a backend knob forces.</summary>
    public static AttentionNumerics WideRange(bool bf16Storage) =>
        (bf16Storage ? Bf16Storage : Exact) with { Refused = AttentionFormats.F16 | AttentionFormats.Int8 | AttentionFormats.Fp8 };

    /// <summary>The narrow formats the call's operands and output are stored in. The planner refuses a call with one of them in a
    /// refused format whichever row would serve it, since a row that widens an operand still reads it narrow.</summary>
    internal static AttentionFormats OperandFormats(in AttentionCall call) =>
        Format(call.Query.DType) | Format(call.Key.DType) | Format(call.Value.DType) | Format(call.Output.DType);

    private static AttentionFormats Format(DType t) =>
        t == DType.F16 ? AttentionFormats.F16 : t == DType.BF16 ? AttentionFormats.Bf16 : t.IsFp8 ? AttentionFormats.Fp8 : AttentionFormats.None;

    /// <summary>True when both multiplies may use the given formats.</summary>
    public bool Permits(AttentionFormats queryKey, AttentionFormats probValue) =>
        (QueryKey & queryKey) == queryKey && (ProbValue & probValue) == probValue;
}
