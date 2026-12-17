using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.LLM.Decision.Clef;

/// <summary>Clef's Qwen3.5 trunk as an <see cref="IDecisionBackbone"/>: <see cref="Qwen35Model.ForwardHiddenStates"/> for the rows, the
/// release's <c>lm_head.weight</c> for the output embedding. The caller keeps the storage of the <c>lm_head</c> tensor.</summary>
public sealed unsafe class Qwen35DecisionBackbone : IDecisionBackbone
{
    private readonly Qwen35Model _model;
    private readonly Tensor _outputEmbedding;

    public Qwen35DecisionBackbone(Qwen35Model model, Tensor outputEmbedding, int hiddenSize)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(outputEmbedding);
        _model = model;
        _outputEmbedding = outputEmbedding;
        HiddenSize = hiddenSize;
    }

    /// <inheritdoc />
    public int HiddenSize { get; }

    /// <inheritdoc />
    public float[] ForwardHiddenStates(IBackend backend, IReadOnlyList<int> ids) => _model.ForwardHiddenStates(backend, ids);

    /// <inheritdoc />
    public float[] OutputEmbeddingRow(int token)
    {
        float[] row = new float[HiddenSize];
        fixed (float* destination = row)
        {
            Qwen35Model.CopyEmbeddingRow(_outputEmbedding, token, HiddenSize, destination);
        }
        return row;
    }

    /// <inheritdoc />
    public void Dispose() => _model.Dispose();
}
