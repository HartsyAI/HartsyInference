namespace HartsyInference.ModelAssets.Tflite;

/// <summary>A TFLite signature: named inputs and outputs of one subgraph.</summary>
/// <param name="key">The signature key, such as <c>serving_default</c>.</param>
/// <param name="subgraphIndex">The subgraph the signature runs.</param>
/// <param name="inputs">Named inputs, in file order.</param>
/// <param name="outputs">Named outputs, in file order.</param>
public sealed class TfliteSignature(string key, int subgraphIndex, IReadOnlyList<TfliteSignatureTensor> inputs,
    IReadOnlyList<TfliteSignatureTensor> outputs)
{
    /// <summary>The signature key.</summary>
    public string Key { get; } = key;

    /// <summary>The subgraph the signature runs.</summary>
    public int SubgraphIndex { get; } = subgraphIndex;

    /// <summary>Named inputs, in file order.</summary>
    public IReadOnlyList<TfliteSignatureTensor> Inputs { get; } = inputs;

    /// <summary>Named outputs, in file order.</summary>
    public IReadOnlyList<TfliteSignatureTensor> Outputs { get; } = outputs;
}
