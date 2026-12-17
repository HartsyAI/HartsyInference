using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.LLM.Decision.Clef;

/// <summary>Clef-2's Qwen4 trunk as an <see cref="IDecisionBackbone"/>: <see cref="Qwen4Model.Hidden(int[])"/> for the rows (the input of
/// <c>lm_head</c>, which is what the release's python reads as <c>last_hidden_state</c> of the text model), the release's <c>lm_head.weight</c>
/// for the output embedding. The model runs on the backend it was loaded on; the backend a decision passes only runs the head. The caller
/// keeps the storage of the <c>lm_head</c> tensor.</summary>
public sealed unsafe class Qwen4DecisionBackbone : IDecisionBackbone
{
    private readonly Qwen4Model _model;
    private readonly Tensor _outputEmbedding;

    public Qwen4DecisionBackbone(Qwen4Model model, Tensor outputEmbedding)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(outputEmbedding);
        _model = model;
        _outputEmbedding = outputEmbedding;
        HiddenSize = model.Config.HiddenSize;
    }

    /// <inheritdoc />
    public int HiddenSize { get; }

    /// <inheritdoc />
    public float[] ForwardHiddenStates(IBackend backend, IReadOnlyList<int> ids)
    {
        if (ids.Count == 0)
        {
            throw new ArgumentException("At least one token is required.", nameof(ids));
        }
        return _model.Hidden(ids as int[] ?? [.. ids]);
    }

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
