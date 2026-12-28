namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>One decoder block and the pattern slots for its mixer and optional feed-forward operation.</summary>
public readonly record struct Mistral5Block(
    int MixerSlot, int? FeedForwardSlot, bool UsesDeltaProduct, bool UsesExperts, bool HasIndexer)
{
    /// <summary>The checkpoint co-locates shortcut MoE weights with the mixer and stores dense FFN weights separately.</summary>
    public int? FeedForwardWeightSlot => UsesExperts ? MixerSlot : FeedForwardSlot;
}
