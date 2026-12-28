using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>Wraps a transcribe delegate plus the disposables a loaded model owns, so each model is a descriptor.</summary>
internal sealed class SttRunner(Func<IBackend, float[], AudioRequest, string> transcribe, params IDisposable?[] disposables) : ISttRunner
{
    /// <inheritdoc/>
    public double? MaxInputSeconds { get; init; }

    /// <inheritdoc/>
    public double? LongFormChunkSeconds { get; init; }

    /// <summary>Optional decode delegate that watches a cancellation token; null for a model that cannot stop mid-decode.</summary>
    internal Func<IBackend, float[], AudioRequest, CancellationToken, string>? TranscribeCancellable { get; init; }

    /// <summary>Optional timestamped-decode delegate; left null by models with no timestamp tokens.</summary>
    internal Func<IBackend, float[], AudioRequest, IReadOnlyList<SttSegment>>? Timed { get; init; }

    /// <summary>Optional timestamped decode that returns the transcript text beside the spans; when null, <see cref="Timed"/>'s spans are joined.</summary>
    internal Func<IBackend, float[], AudioRequest, CancellationToken, (string Text, IReadOnlyList<SttSegment> Segments)>? TimedWithText { get; init; }

    /// <summary>Optional score-transcription delegate; left null by every model but SheetSage2.</summary>
    internal Func<IBackend, float[], AudioRequest, CancellationToken, Action<int, int>?, ScoreTranscriptResult>? Scored { get; init; }

    /// <summary>Lists the model's device weights; null for a model that does not list them.</summary>
    internal Func<IEnumerable<Tensor>>? WeightSource { get; init; }

    /// <inheritdoc/>
    public IEnumerable<Tensor> Weights => WeightSource?.Invoke() ?? [];

    /// <inheritdoc/>
    public string Transcribe(IBackend backend, float[] audioMono, AudioRequest request) => transcribe(backend, audioMono, request);

    /// <inheritdoc/>
    public string Transcribe(IBackend backend, float[] audioMono, AudioRequest request, CancellationToken cancel)
        => TranscribeCancellable is null ? transcribe(backend, audioMono, request) : TranscribeCancellable(backend, audioMono, request, cancel);

    /// <inheritdoc/>
    public IReadOnlyList<SttSegment>? TranscribeTimed(IBackend backend, float[] audioMono, AudioRequest request)
        => Timed?.Invoke(backend, audioMono, request);

    /// <inheritdoc/>
    public (string? Text, IReadOnlyList<SttSegment> Segments)? TranscribeTimedWithText(IBackend backend, float[] audioMono, AudioRequest request, CancellationToken cancel = default)
    {
        if (TimedWithText is not null)
        {
            return TimedWithText(backend, audioMono, request, cancel);
        }
        IReadOnlyList<SttSegment>? segments = TranscribeTimed(backend, audioMono, request);
        return segments is null ? null : (segments.Count > 0 ? SttSegment.Join(segments) : null, segments);
    }

    public ScoreTranscriptResult? TranscribeScore(IBackend backend, float[] audioMono, AudioRequest request, CancellationToken cancel = default,
        Action<int, int>? progress = null)
        => Scored?.Invoke(backend, audioMono, request, cancel, progress);

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (IDisposable? disposable in disposables)
        {
            disposable?.Dispose();
        }
    }
}
