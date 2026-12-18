namespace HartsyInference.Audio.Models.Music;

/// <summary>The stages of a YuE2 song in run order. A resume starts at <see cref="Semantic"/>, <see cref="Acoustic"/> or <see cref="Decode"/>.</summary>
public enum Yue2Stage
{
    /// <summary>The ABC score.</summary>
    Score = 0,

    /// <summary>The semantic codec tokens.</summary>
    Semantic = 1,

    /// <summary>The acoustic flow, which makes the latents.</summary>
    Acoustic = 2,

    /// <summary>The VAE decode to a waveform.</summary>
    Decode = 3,
}
