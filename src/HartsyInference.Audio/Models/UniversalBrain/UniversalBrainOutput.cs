namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>What the encoder returns for one window.</summary>
/// <param name="Channels">Channels of the input, in its order.</param>
/// <param name="Patches">Time patches per channel.</param>
/// <param name="Width">Token width.</param>
/// <param name="Tokens"><c>[Channels, Patches, Width]</c>, row-major; the rows of a padding channel (every coordinate <c>−0.1</c>) are zero.</param>
/// <param name="Registers"><c>[Registers, Width]</c>: the register tokens after the encoder, which see every real token.</param>
public sealed record UniversalBrainOutput(int Channels, int Patches, int Width, float[] Tokens, float[] Registers)
{
    /// <summary>The token of <paramref name="channel"/> at time patch <paramref name="patch"/>.</summary>
    public ReadOnlySpan<float> Token(int channel, int patch) => Tokens.AsSpan(((channel * Patches) + patch) * Width, Width);
}
