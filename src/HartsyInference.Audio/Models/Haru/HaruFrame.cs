namespace HartsyInference.Audio.Models.Haru;

/// <summary>One 133 ms frame of the model: its audio (3200 samples at 24 kHz, clamped to plus or minus one), the text token it
/// emitted and the text that token adds.</summary>
public sealed record HaruFrame(float[] Audio, int Token, string Text, int Index, double Seconds, bool Done)
{
    /// <summary>The RMS of this frame's token embedding (the text token the model was fed), of the model's own audio and of the user's audio as the trunk
    /// received them; only the first is set for a position that carries no audio. Zero for frame 0 of a conversation.</summary>
    public float TokenEmbeddingRms { get; init; }

    /// <inheritdoc cref="TokenEmbeddingRms"/>
    public float ModelStreamRms { get; init; }

    /// <inheritdoc cref="TokenEmbeddingRms"/>
    public float UserStreamRms { get; init; }

    /// <summary>The PAD (silent) token's logit at this frame, in F32, after the end-of-speech bias.</summary>
    public float PadLogit { get; init; }

    /// <summary>The EOP (stop speaking) token's logit at this frame, in F32, after the bias.</summary>
    public float EopLogit { get; init; }

    /// <summary>The most likely text tokens and their logits, best first; empty unless <see cref="HaruDuplexOptions.TopLogits"/> asked for them.</summary>
    public IReadOnlyList<(int Token, float Logit)> TopLogits { get; init; } = [];
}
