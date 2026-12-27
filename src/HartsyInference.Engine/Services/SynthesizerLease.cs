using HartsyInference.Core.Backends;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary><see cref="ISynthesizerLease"/> over a pinned <see cref="ITtsRunner"/>: builds each job exactly as
/// <see cref="SpeechService"/> does and runs it on the engine's backend under the lease's call lock.</summary>
internal sealed class SynthesizerLease : AudioRunnerLease, ISynthesizerLease
{
    private readonly ITtsRunner _runner;
    // Never stale: a backend change revokes the lease before the engine drops this backend.
    private readonly IBackend _backend;
    private readonly string? _weightsVoice;
    private readonly Func<TtsJob, float[]>? _guardedSynthesis;

    /// <summary>Pins <paramref name="key"/> in the engine's TTS cache. <paramref name="weightsVoice"/> is the voice the
    /// loaded weights ARE for a descriptor whose voice selects them (Piper), else null.</summary>
    internal SynthesizerLease(AudioRuntime runtime, string key, ITtsRunner runner, IBackend backend, string? weightsVoice,
        Func<TtsJob, float[]>? guardedSynthesis = null)
        : base(runtime, runtime.Tts, key)
    {
        _runner = runner;
        _backend = backend;
        _weightsVoice = weightsVoice;
        _guardedSynthesis = guardedSynthesis;
        SampleRate = runner.SampleRate;
    }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <inheritdoc/>
    public float[] Synthesize(string text, SpeechRequest options) => Synthesize(text, options, CancellationToken.None);

    /// <inheritdoc/>
    public float[] Synthesize(string text, SpeechRequest options, CancellationToken cancel)
    {
        ThrowIfClosed();
        cancel.ThrowIfCancellationRequested();
        if (string.IsNullOrWhiteSpace(text))
        {
            throw new ArgumentException("No text supplied to synthesize.", nameof(text));
        }
        ArgumentNullException.ThrowIfNull(options);
        if (options.Memory is not null)
            throw new NotSupportedException("A pinned speech runner cannot apply per-call memory controls. Use SynthesizeAsync for a new placement.");
        // The service would load another runner for this voice; this lease holds one set of weights.
        if (_weightsVoice is not null && SpeechService.IsNamedVoice(options.Voice)
            && !string.Equals(options.Voice, _weightsVoice, StringComparison.Ordinal))
        {
            throw new ArgumentException($"This lease holds the '{_weightsVoice}' voice; open a lease for "
                + $"'{options.Voice}' to speak with it.", nameof(options));
        }
        (float[]? referenceMono, string? referenceWavPath) = SpeechService.MaterializeReference(options.Reference);
        try
        {
            using CancellationTokenSource? linked = cancel.CanBeCanceled
                ? CancellationTokenSource.CreateLinkedTokenSource(cancel, Closing) : null;
            TtsJob job = SpeechService.BuildJob(text, options, referenceMono, referenceWavPath, linked?.Token ?? Closing);
            float[] samples;
            using (BeginCall())
            {
                ThrowIfClosed();
                try
                {
                    samples = _guardedSynthesis is null ? _runner.Synthesize(_backend, job) : _guardedSynthesis(job);
                }
                catch (OperationCanceledException) when (Closing.IsCancellationRequested && !cancel.IsCancellationRequested)
                {
                    ThrowIfClosed();
                    throw;
                }
            }
            if (samples is null || samples.Length == 0)
            {
                throw new InvalidOperationException("The text-to-speech model produced no audio.");
            }
            return samples;
        }
        finally
        {
            SpeechService.DeleteTempReference(referenceWavPath);
        }
    }
}
