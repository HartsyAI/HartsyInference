using HartsyInference.Core.Backends;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Audio;

/// <summary>Wraps a synth delegate plus the disposables a loaded model owns, so each model is a descriptor.</summary>
internal sealed class MusicRunner(
    int sampleRate,
    Func<IBackend, MusicRequest, StagedProgress?, CancellationToken, MusicAudio> synth,
    params IDisposable?[] disposables) : IMusicRunner
{
    /// <summary>Optional score-planning delegate; left null by models that render straight from the prompt.</summary>
    internal Func<IBackend, MusicRequest, StagedProgress?, CancellationToken, ScorePlanResult>? Planner { get; init; }

    /// <summary>The checkpoint identity a stage bundle records; null for a family that saves no stages.</summary>
    internal CheckpointIdentity? Identity { get; init; }

    /// <summary>Immutable facts for the loaded CPU checkpoint, independent of later file changes.</summary>
    internal MusicGenHostProfile? MusicGenInventory { get; init; }

    /// <summary>Optional context-budget delegate; left null by models with no token budget to report.</summary>
    internal Func<MusicRequest, ScorePlanResult>? Budgeter { get; init; }

    /// <inheritdoc/>
    public int SampleRate => sampleRate;

    /// <inheritdoc/>
    public CheckpointIdentity? StageIdentity => Identity;

    /// <inheritdoc/>
    public MusicAudio Synthesize(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
        => synth(backend, request, progress, cancel);

    /// <inheritdoc/>
    public ScorePlanResult? PlanScore(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel)
        => Planner?.Invoke(backend, request, progress, cancel);

    /// <inheritdoc/>
    public ScorePlanResult? Budget(MusicRequest request) => Budgeter?.Invoke(request);

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (IDisposable? disposable in disposables)
        {
            disposable?.Dispose();
        }
    }
}
