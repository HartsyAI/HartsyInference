using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Generation.Speculation;

/// <summary>Opens a sequence-owned draft before prefill so it can collect target features. Null retains prompt lookup.</summary>
internal interface ISequenceDraft
{
    ISpeculativeDraftProvider? OpenDraft(ISequenceState state);
}
