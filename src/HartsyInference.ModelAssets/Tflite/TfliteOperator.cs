namespace HartsyInference.ModelAssets.Tflite;

/// <summary>One operator of a TFLite subgraph: its code, tensor inputs and outputs, and options.</summary>
/// <param name="index">Position in the subgraph's operator list, which is execution order.</param>
/// <param name="code">The operator-code table entry.</param>
/// <param name="inputs">Input tensor indices; -1 marks an omitted optional input.</param>
/// <param name="outputs">Output tensor indices.</param>
/// <param name="intermediates">Intermediate tensor indices, usually empty.</param>
/// <param name="builtinOptions">The <c>BuiltinOptions</c> union member.</param>
/// <param name="builtinOptions2">The <c>BuiltinOptions2</c> union member.</param>
public sealed class TfliteOperator(int index, TfliteOperatorCode code, IReadOnlyList<int> inputs,
    IReadOnlyList<int> outputs, IReadOnlyList<int> intermediates, TfliteOptions builtinOptions,
    TfliteOptions builtinOptions2)
{
    /// <summary>Position in the subgraph's operator list.</summary>
    public int Index { get; } = index;

    /// <summary>The operator-code table entry.</summary>
    public TfliteOperatorCode Code { get; } = code;

    /// <summary>The effective builtin code.</summary>
    public TfliteBuiltinOperator BuiltinCode => Code.BuiltinCode;

    /// <summary>Input tensor indices; -1 marks an omitted optional input.</summary>
    public IReadOnlyList<int> Inputs { get; } = inputs;

    /// <summary>Output tensor indices.</summary>
    public IReadOnlyList<int> Outputs { get; } = outputs;

    /// <summary>Intermediate tensor indices.</summary>
    public IReadOnlyList<int> Intermediates { get; } = intermediates;

    /// <summary>The <c>BuiltinOptions</c> union member.</summary>
    public TfliteOptions BuiltinOptions { get; } = builtinOptions;

    /// <summary>The <c>BuiltinOptions2</c> union member, used by newer operators.</summary>
    public TfliteOptions BuiltinOptions2 { get; } = builtinOptions2;

    /// <inheritdoc />
    public override string ToString() => $"{Index}:{Code}";
}
