namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>The encoder's output over every window of a recording.</summary>
/// <param name="Windows">Windows cut from the recording.</param>
/// <param name="Channels">Channels of the input.</param>
/// <param name="Patches">Time patches per channel and window.</param>
/// <param name="Width">Token width.</param>
/// <param name="Registers">Register tokens per window.</param>
/// <param name="Tokens"><c>[Windows, Channels, Patches, Width]</c>, row-major.</param>
/// <param name="RegisterTokens"><c>[Windows, Registers, Width]</c>, row-major.</param>
/// <param name="WindowStartSeconds">Where each window starts in the recording, in seconds.</param>
/// <param name="SampleRateHz">The rate the encoder read.</param>
public sealed record UniversalBrainEmbedding(
    int Windows, int Channels, int Patches, int Width, int Registers,
    float[] Tokens, float[] RegisterTokens, double[] WindowStartSeconds, double SampleRateHz);
