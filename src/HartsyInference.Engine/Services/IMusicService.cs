using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Typed text-to-music surface (MusicGen/AudioGen/ACE-Step/YuE/HeartMuLa), including continuation/repaint/cover editing modes.</summary>
public interface IMusicService
{
    /// <summary>Runs every check <see cref="GenerateAsync"/> runs before it loads anything, and nothing else: it opens no backend, loads and downloads nothing, and logs nothing.
    /// A caller calls it before fetching a model, so a request the family cannot run fails before the download rather than after. <paramref name="scoreOnly"/> checks the request as a score pass.</summary>
    /// <exception cref="ArgumentException">A value is out of range or the request is malformed; <see cref="ArgumentOutOfRangeException"/> for a duration past the family's limit.</exception>
    /// <exception cref="NotSupportedException">The family cannot honour an input the request sets, or plans no score.</exception>
    void Validate(ModelSpec spec, MusicRequest request, bool scoreOnly = false);

    /// <summary>Opens the header of the checkpoint file <paramref name="spec"/> names, when that file exists, and closes it. Nothing is loaded. A caller that
    /// starts a stream before the run calls it first, so a file that is not a checkpoint is refused as a plain status, before any stream opens.</summary>
    /// <exception cref="HartsyInference.Core.Exceptions.UnsupportedModelException">The file is not a safetensors or GGUF checkpoint.</exception>
    void CheckCheckpoint(ModelSpec spec) { }

    /// <summary>Generates music for <paramref name="request"/>.</summary>
    Task<AudioResult> GenerateAsync(ModelSpec spec, MusicRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default);

    /// <summary>Writes the symbolic score for <paramref name="request"/> without rendering it — seconds rather
    /// than minutes, so a score can be planned, edited and fed back before any audio is paid for.</summary>
    /// <param name="progress">Receives the loading and score stages as they run.</param>
    /// <exception cref="NotSupportedException">The selected model does not plan a score.</exception>
    Task<ScorePlanResult> PlanScoreAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default,
        IProgress<StepPreview>? progress = null);

    /// <summary>Reports what the context leaves for audio behind this request's prompt and score.</summary>
    /// <exception cref="NotSupportedException">The selected model has no token budget to report.</exception>
    Task<ScorePlanResult> BudgetAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default);
}
