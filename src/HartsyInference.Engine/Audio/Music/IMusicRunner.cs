using HartsyInference.Core.Backends;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Audio;

/// <summary>A loaded music model reduced to: prompt → PCM at <see cref="SampleRate"/>. The progress sink is null when nobody listens; the cancellation token is observed inside the synth loop so a stop request interrupts long autoregressive decodes mid-flight.</summary>
internal interface IMusicRunner : IDisposable
{
    /// <summary>Output sample rate in Hz.</summary>
    int SampleRate { get; }

    /// <summary>Generates audio for <paramref name="request"/>.</summary>
    MusicAudio Synthesize(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel);

    /// <summary>Writes the symbolic plan without rendering it; null on models that do not plan one.</summary>
    ScorePlanResult? PlanScore(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken cancel);

    /// <summary>The checkpoint this runner loaded, as a stage bundle records it; null on families that save no stages.</summary>
    CheckpointIdentity? StageIdentity => null;

    /// <summary>Reports what the context leaves for audio; null on models with no such budget.</summary>
    ScorePlanResult? Budget(MusicRequest request);
}
