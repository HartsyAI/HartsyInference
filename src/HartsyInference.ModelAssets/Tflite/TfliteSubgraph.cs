namespace HartsyInference.ModelAssets.Tflite;

/// <summary>One TFLite subgraph: its tensors, graph inputs and outputs, and operators in execution order.</summary>
/// <param name="index">Position in the model's subgraph list; control-flow operators refer to subgraphs by it.</param>
/// <param name="name">The subgraph name, or an empty string.</param>
/// <param name="tensors">Every tensor of the subgraph, indexed as the operators refer to them.</param>
/// <param name="inputs">Graph input tensor indices.</param>
/// <param name="outputs">Graph output tensor indices.</param>
/// <param name="operators">Operators in execution order.</param>
public sealed class TfliteSubgraph(int index, string name, IReadOnlyList<TfliteTensor> tensors,
    IReadOnlyList<int> inputs, IReadOnlyList<int> outputs, IReadOnlyList<TfliteOperator> operators)
{
    /// <summary>Position in the model's subgraph list.</summary>
    public int Index { get; } = index;

    /// <summary>The subgraph name, or an empty string.</summary>
    public string Name { get; } = name;

    /// <summary>Every tensor of the subgraph.</summary>
    public IReadOnlyList<TfliteTensor> Tensors { get; } = tensors;

    /// <summary>Graph input tensor indices.</summary>
    public IReadOnlyList<int> Inputs { get; } = inputs;

    /// <summary>Graph output tensor indices.</summary>
    public IReadOnlyList<int> Outputs { get; } = outputs;

    /// <summary>Operators in execution order.</summary>
    public IReadOnlyList<TfliteOperator> Operators { get; } = operators;
}
