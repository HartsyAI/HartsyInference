using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.LLM.Decision.Clef;

/// <summary>The two trunks a Clef release can have, as <see cref="DecisionBackbone"/>s: Qwen3.5 for Clef, Qwen4 for Clef-2.</summary>
internal static unsafe class ClefBackbones
{
    /// <summary>Clef's trunk: <see cref="Qwen35Model.ForwardHiddenStates"/> for the rows (it cannot be interrupted, so a cancel is checked before it runs) and the
    /// release's <c>lm_head.weight</c> for the output embedding, whose storage the caller keeps. The backbone owns <paramref name="trunk"/>.</summary>
    public static DecisionBackbone ForQwen35(Qwen35Model trunk, Tensor lmHead, int hiddenSize) => new(
        hiddenSize,
        (backend, ids, _) => trunk.ForwardHiddenStates(backend, ids),
        (token, destination) =>
        {
            fixed (float* row = destination)
            {
                Qwen35Model.CopyEmbeddingRow(lmHead, token, hiddenSize, row);
            }
        },
        trunk);

    /// <summary>Clef-2's trunk: <see cref="Qwen4Model.Hidden(int[], CancellationToken)"/> for the rows (the input of <c>lm_head</c>, which the release's python reads as
    /// <c>last_hidden_state</c> of the text model; it stops at a pass boundary) and the model's own <c>lm_head</c> table for the output embedding, decoded
    /// as held. The model runs on the backend it was loaded on; the backend a decision passes only runs the head. The backbone owns <paramref name="trunk"/>.</summary>
    public static DecisionBackbone ForQwen4(Qwen4Model trunk) => new(
        trunk.Config.HiddenSize,
        (_, ids, cancel) => trunk.Hidden(ids as int[] ?? [.. ids], cancel),
        trunk.OutputEmbeddingRow,
        trunk);
}
