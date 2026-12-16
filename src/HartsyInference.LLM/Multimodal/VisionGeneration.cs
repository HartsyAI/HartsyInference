namespace HartsyInference.LLM.Multimodal;

/// <summary>A vision answer: the generated text, and whether decoding ended on a stop token (false: the token budget ran out first).</summary>
public readonly record struct VisionGeneration(string Text, bool StoppedOnToken)
{
    /// <summary>The rows the prefill consumed: the prompt's text tokens plus every image placeholder row, the count the generator logs. Never 0 for a run that prefilled.</summary>
    public int PromptTokens { get; init; }

    /// <summary>The tokens decoding emitted, the stop token excluded. A token can decode to no text (a control id) or to a literal that
    /// re-encodes as several tokens, so the text does not give this count back.</summary>
    public int Tokens { get; init; }

    /// <summary>The reasoning the reply's parser split from <see cref="Text"/>, which is then only the answer. Null when the generator
    /// did not parse, and the caller splits the raw text.</summary>
    public string? Reasoning { get; init; }

    /// <summary>Prefill wall time in milliseconds: the image's encoding by its tower plus the forward from the prompt's embeddings to the
    /// first sampled token.
    /// Building and tokenizing the prompt are outside, as on the text route; 0 when not timed.</summary>
    public double PrefillMilliseconds { get; init; }

    /// <summary>Decode wall time in milliseconds: from the first sampled token to the last decode step; 0 when not timed.</summary>
    public double DecodeMilliseconds { get; init; }
}
