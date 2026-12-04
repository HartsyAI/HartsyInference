namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>Upstream's no-barge-in gate: until the user's first utterance is complete, the Intent is not asked and the chunk takes a forced
/// <c>&lt;wait&gt;</c>.</summary>
/// <param name="ReleaseBlock">The first global chunk index the Intent decides, or null when the user said nothing (every chunk is gated).</param>
public sealed record DuoSpeechGate(double? FirstUserStartMs, double? FirstUserEndMs, int? FirstUserStartBlock, int? FirstUserEndBlock,
    int? ReleaseBlock)
{
    /// <summary>The gap between tokens that ends an utterance: one chunk.</summary>
    public const double UtteranceSilenceMs = DuoIntentText.FramesPerChunk * 1000.0 / DuoIntentText.Fps;

    /// <summary>Whether global chunk <paramref name="index"/> takes a forced wait.</summary>
    public bool Applies(int index) => ReleaseBlock is not int release || index < release;
}
