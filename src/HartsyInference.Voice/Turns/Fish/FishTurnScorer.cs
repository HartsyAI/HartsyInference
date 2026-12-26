namespace HartsyInference.Voice.Turns.Fish;

/// <summary>Write eight Realtime1-Mini ATD logits in <see cref="FishTurnToken"/> order for one caller window.</summary>
/// <param name="window">On reset, discard all history and prime with four silent chunks. A nonzero speaking
/// turn selects the playing state. The caller retains ownership of the audio.</param>
/// <param name="resetPrefix">When present, clear the model cache and resume with this background token,
/// retaining the audio clock and skipping preroll. A fresh window reset takes priority.</param>
/// <param name="logits">Borrowed destination. Write every element before returning.</param>
/// <param name="cancellationToken">Cancelled when the call ends.</param>
public delegate void FishTurnScorer(VoiceInterruptionWindow window, FishTurnToken? resetPrefix, Span<float> logits,
    CancellationToken cancellationToken);
