namespace HartsyInference.LLM.Multimodal;

/// <summary>A vision answer: the generated text, and whether decoding ended on a stop token (false: the token budget ran out first).</summary>
public readonly record struct VisionGeneration(string Text, bool StoppedOnToken)
{
    /// <summary>The tokens decoding emitted, the stop token excluded. A token can decode to no text (a control id) or to a literal that
    /// re-encodes as several tokens, so the text does not give this count back.</summary>
    public int Tokens { get; init; }
}
