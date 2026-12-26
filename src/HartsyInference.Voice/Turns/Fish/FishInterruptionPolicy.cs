namespace HartsyInference.Voice.Turns.Fish;

/// <summary>Interrupt audible replies only when a Realtime1-Mini ATD scorer says the caller takes the floor.</summary>
public sealed class FishInterruptionPolicy : IVoiceInterruptionPolicy
{
    private readonly FishTurnScorer _score;
    private readonly FishTurnDecoder _decoder = new();
    private FishTurnToken? _prefix;
    private int _takenTurn;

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
            _takenTurn = 0;
        }
        Span<float> logits = stackalloc float[8];
        logits.Fill(float.NaN);
        _score(window, _prefix, logits, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        FishTurnDecision decision = _decoder.Decode(logits);
        _prefix = decision.ResetPrefix;
        // The first onset can land inside the playback holdoff. Renew the request only on
        // subsequent caller speech, so silence or an acknowledgement cannot trigger it later.
        if (decision.Decoded == FishTurnToken.End || window.SpeakingTurn != _takenTurn)
        {
            _takenTurn = 0;
        }
        if (decision.Decoded == FishTurnToken.Taken)
        {
            _takenTurn = window.SpeakingTurn;
        }
        return _takenTurn != 0 && decision.Aggregated != FishTurnToken.Backchannel
            && (decision.Raw != FishTurnToken.Backchannel || decision.Decoded == FishTurnToken.Taken)
            && decision.Decoded is FishTurnToken.Taken or FishTurnToken.Speaking or FishTurnToken.Resumed;
    }
}
