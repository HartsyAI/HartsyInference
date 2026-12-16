namespace HartsyInference.ModelAssets.Tflite;

/// <summary>One entry of a TFLite model's operator-code table.</summary>
/// <param name="builtinCode">The effective builtin code: the larger of the deprecated byte field and the int32 field,
/// since codes above 127 live only in the latter.</param>
/// <param name="customCode">The custom operator name when <paramref name="builtinCode"/> is
/// <see cref="TfliteBuiltinOperator.Custom"/>.</param>
/// <param name="version">The operator version the converter recorded.</param>
public sealed class TfliteOperatorCode(TfliteBuiltinOperator builtinCode, string? customCode, int version)
{
    /// <summary>The effective builtin operator code.</summary>
    public TfliteBuiltinOperator BuiltinCode { get; } = builtinCode;

    /// <summary>The custom operator name, or null for a builtin.</summary>
    public string? CustomCode { get; } = customCode;

    /// <summary>The operator version.</summary>
    public int Version { get; } = version;

    /// <inheritdoc />
    public override string ToString() => CustomCode ?? BuiltinCode.ToString();
}
