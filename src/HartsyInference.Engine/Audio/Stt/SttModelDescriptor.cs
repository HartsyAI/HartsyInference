using HartsyInference.Audio.Cache;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>Per-model specifics for the generic transcription path: how to turn a variant hint into a HuggingFace repo, how to load it, and the rate the input audio is decoded to first.</summary>
internal sealed class SttModelDescriptor
{
    /// <summary>Audio cache directory used by the loader for this model's files.</summary>
    internal string CacheCategory { get; init; } = "stt";

    /// <summary>Maps the request's variant hint to a HuggingFace repo id.</summary>
    internal required Func<string, string> ResolveRepo { get; init; }

    /// <summary>Loads the repo (downloading on first use) into a uniform runner.</summary>
    internal required Func<string, CancellationToken, Task<ISttRunner>> LoadAsync { get; init; }

    /// <summary>Rate the input is decoded to before transcription (Whisper/Moonshine 16 kHz; Kyutai 24 kHz).</summary>
    internal int InputSampleRate { get; init; } = 16_000;

    /// <summary>Name to report when a caller asks a transcription-only runner to translate.</summary>
    internal string? TranscriptionOnlyName { get; init; }

    /// <summary>Check the task before loading a batch runner or decoding with a leased runner.</summary>
    internal void ValidateTask(AudioRequest request, string parameterName)
    {
        if (request.Translate && TranscriptionOnlyName is { } name)
        {
            throw new ArgumentException($"{name} cannot translate speech to English. Use multilingual Whisper for translation.", parameterName);
        }
    }

    /// <summary>The files this model pulls, or null for a family whose weight list is still implicit in its
    /// load path. Set it and the model becomes pre-downloadable; leave it and prefetch reports the family as
    /// unsupported instead of pretending to install it.
    ///
    /// <para>Async because a sharded family cannot know its own file list without first reading the shard
    /// index, which is itself a (small) download.</para></summary>
    internal Func<string, CancellationToken, Task<IReadOnlyList<AudioModelFile>>>? ResolveFiles { get; init; }

    /// <summary>The git revision a variant is pinned to, for the prefetch to fetch what the load path fetches; null (or a null result) means the default branch.</summary>
    internal Func<string, string?>? ResolveRevision { get; init; }

    /// <summary>The model writes a score of music rather than text of speech, so its full result is a <see cref="Requests.ScoreTranscriptResult"/>.</summary>
    internal bool WritesScore { get; init; }

    /// <summary>Refuses a backend the model cannot run on, before anything is fetched or loaded; null for a model that runs anywhere. The load path calls the same check, so a runner is never built that its device could not use.</summary>
    internal Action<IBackend>? RequireBackend { get; init; }
}
