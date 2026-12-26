namespace HartsyInference.Voice;

/// <summary>One uninterrupted 320 ms window of raw 16 kHz mono caller audio, normalized to ±1.</summary>
/// <param name="SessionId">Identifies the call. A stateful policy needs a separate instance per session.</param>
/// <param name="FirstSample">Inclusive sample offset on the input timeline, including lost samples.</param>
/// <param name="SpeakingTurn">The audible reply for this entire window, or zero while listening.</param>
/// <param name="Reset">Clear streaming state before this window following a discontinuity or reply change.</param>
/// <param name="Samples">Borrowed only for the duration of <see cref="IVoiceInterruptionPolicy.ShouldInterrupt"/>.</param>
public readonly record struct VoiceInterruptionWindow(Guid SessionId, long FirstSample, int SpeakingTurn,
    bool Reset, ReadOnlyMemory<float> Samples);

/// <summary>Optional per-call classifier for deciding whether overlapping speech should stop an audible reply.</summary>
public interface IVoiceInterruptionPolicy
{
    /// <summary>Runs serially off the audio thread. Honor cancellation promptly when the call ends.</summary>
    /// <remarks>Overrides the probability and duration thresholds for interruption. Speech detection, endpointing
    /// and the configured holdoff still apply. Throwing disables this policy for the rest of the call.</remarks>
    /// <returns>True to interrupt the current reply, subject to speech activity, timing and freshness checks.</returns>
    bool ShouldInterrupt(VoiceInterruptionWindow window, CancellationToken cancellationToken);
}
