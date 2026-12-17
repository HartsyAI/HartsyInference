using HartsyInference.LLM.Sampling;

namespace HartsyInference.Audio.Models.Haru;

/// <summary>How a conversation samples and starts. The defaults are the reference implementation's.</summary>
public sealed record HaruDuplexOptions
{
    /// <summary>Audio guidance weight, valid from 1 to 2.</summary>
    public float GuidanceScale { get; init; } = 1.5f;

    /// <summary>Text sampling temperature; zero or less takes the most likely token.</summary>
    public float Temperature { get; init; } = 0.7f;

    /// <summary>Sampling keeps only this many of the most likely tokens; zero or less keeps all.</summary>
    public int TopK { get; init; } = 25;

    /// <summary>Sampling keeps the smallest set of tokens whose probabilities add up to this; 1 keeps all.</summary>
    public float TopP { get; init; } = 1.0f;

    /// <summary>The repetition penalty of the text stream; null turns it off.</summary>
    public DryOptions? Dry { get; init; } = new();

    /// <summary>Added to the EOP logit: above zero the model starts to speak sooner.</summary>
    public float EopBias { get; init; }

    /// <summary>The model opens the conversation.</summary>
    public bool SpeakFirst { get; init; }

    /// <summary>Frames after which the conversation is done: 60 minutes.</summary>
    public int MaxFrames { get; init; } = 27_000;

    /// <summary>The longest voice reference that is kept, counted from its end.</summary>
    public double ReferenceSeconds { get; init; } = HaruAudio.MaxReferenceSeconds;

    /// <summary>How many of the most likely text tokens every frame reports in <see cref="HaruFrame.TopLogits"/>; zero reports none. A diagnostic: it
    /// scans the vocabulary once per frame.</summary>
    public int TopLogits { get; init; }

    /// <summary>Seed of the sampler and of the default noise source.</summary>
    public int Seed { get; init; } = 1;
}
