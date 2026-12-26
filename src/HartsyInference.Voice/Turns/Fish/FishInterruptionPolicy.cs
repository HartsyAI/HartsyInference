namespace HartsyInference.Voice.Turns.Fish;

/// <summary>Interrupt audible replies only when a Realtime1-Mini ATD scorer says the caller takes the floor.</summary>
public sealed class FishInterruptionPolicy : IVoiceInterruptionPolicy
{
    private readonly FishTurnScorer _score;
    private readonly FishTurnDecoder _decoder = new();
    private FishTurnToken? _prefix;

    /// <summary>Borrow a streaming scorer for one voice session.</summary>
    public FishInterruptionPolicy(FishTurnScorer score)
    {
        ArgumentNullException.ThrowIfNull(score);
        _score = score;
    }

    /// <inheritdoc/>
    public bool ShouldInterrupt(VoiceInterruptionWindow window, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (window.Reset)
        {
            _decoder.Reset();
            _prefix = null;
        }
        Span<float> logits = stackalloc float[8];
        logits.Fill(float.NaN);
        _score(window, _prefix, logits, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        FishTurnDecision decision = _decoder.Decode(logits);
        _prefix = decision.ResetPrefix;
        return window.SpeakingTurn != 0 && decision.Decoded == FishTurnToken.Taken;
    }
}
