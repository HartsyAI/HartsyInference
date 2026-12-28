using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>A loaded speech-to-text model reduced to: transcribe a mono waveform (already at the descriptor's input rate) to text, and — where the architecture emits timestamps — to timed segments.</summary>
internal interface ISttRunner : IDisposable
{
    /// <summary>Transcribes <paramref name="audioMono"/> under the request's language/task options.</summary>
    string Transcribe(IBackend backend, float[] audioMono, AudioRequest request);

    /// <summary>Transcribes like <see cref="Transcribe(IBackend, float[], AudioRequest)"/> and stops at the next safe point when <paramref name="cancel"/> fires; a runner
    /// with no such point finishes the decode.</summary>
    string Transcribe(IBackend backend, float[] audioMono, AudioRequest request, CancellationToken cancel) => Transcribe(backend, audioMono, request);

    /// <summary>Transcribes into timestamped spans, or returns null when the architecture has no timestamp mechanism (Moonshine and Kyutai emit no timestamp tokens, so they always return null here).</summary>
    IReadOnlyList<SttSegment>? TranscribeTimed(IBackend backend, float[] audioMono, AudioRequest request);

    /// <summary>Transcribes into timestamped spans together with the transcript text itself, for a model whose spans cannot spell the text back (punctuation,
    /// spaces and words the alignment could not time are not in them). The text is the model's own, empty for silence; it is null when the runner has none
    /// (the default: the spans joined, or null when there are none, so the caller decodes plainly as it always did). Stops at the next safe point when
    /// <paramref name="cancel"/> fires; a runner with no such point ignores it, as <see cref="Transcribe(IBackend, float[], AudioRequest, CancellationToken)"/> does.</summary>
    (string? Text, IReadOnlyList<SttSegment> Segments)? TranscribeTimedWithText(IBackend backend, float[] audioMono, AudioRequest request, CancellationToken cancel = default)
    {
        IReadOnlyList<SttSegment>? segments = TranscribeTimed(backend, audioMono, request);
        return segments is null ? null : (segments.Count > 0 ? SttSegment.Join(segments) : null, segments);
    }

    /// <summary>Longest audio one call decodes whole, in seconds; null means the model handles any length itself.</summary>
    double? MaxInputSeconds { get; }

    /// <summary>Preferred chunk length for recordings exceeding the single-decode limit, or null to use that limit.</summary>
    double? LongFormChunkSeconds => null;

    /// <summary>Transcribes music into a symbolic score, or returns null for the speech models, which have no
    /// notion of one. Only SheetSage2 implements this. It stops at the next safe point when <paramref name="cancel"/> fires and reports
    /// (done, total) ticks to <paramref name="progress"/>.</summary>
    ScoreTranscriptResult? TranscribeScore(IBackend backend, float[] audioMono, AudioRequest request, CancellationToken cancel = default,
        Action<int, int>? progress = null);

    /// <summary>The weights a decode places on the device, for a caller that places them ahead of it; empty when the model does not list them.</summary>
    IEnumerable<Tensor> Weights => [];
}
