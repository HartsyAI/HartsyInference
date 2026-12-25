using HartsyInference.Audio.Cache;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>Per-model specifics for the generic music path.</summary>
internal sealed class MusicModelDescriptor
{
    /// <summary>The files this model pulls, or null for a family whose weight list is still implicit in its
    /// load path. Set it and the model becomes pre-downloadable; leave it and prefetch reports the family as
    /// unsupported rather than pretending to install it.</summary>
    internal Func<AudioModelSelector, CancellationToken, Task<IReadOnlyList<AudioModelFile>>>? ResolveFiles { get; init; }

    /// <summary>True for HF-auto-downloaded models (MusicGen/AudioGen/HeartMuLa); false for placed checkpoints.</summary>
    internal required bool ManagesOwnWeights { get; init; }

    /// <summary>Whether this loader actually places language-model layers across the supplied shard devices.</summary>
    internal bool SupportsLayerSharding { get; init; }

    /// <summary>Stable cache key for a resolved selector (an HF repo id, or the local checkpoint path).</summary>
    internal required Func<AudioModelSelector, string> CacheKey { get; init; }

    /// <summary>Loads the model into a runner. The context carries the primary backend (pipelines that bind to a device at construction — ACE-Step) plus the shard/quant placement the big-LM families (YuE) consume; the others ignore it.</summary>
    internal required Func<MusicLoadContext, AudioModelSelector, CancellationToken, Task<IMusicRunner>> LoadAsync { get; init; }

    /// <summary>The stages a run of this family reports, in order, with their relative cost; may depend on the request (YuE2 plans a score only when none is supplied). Only stages the pipeline really ticks belong in it, so the stage count a host sees is the count it gets.</summary>
    internal required Func<MusicRequest, IReadOnlyList<(string Name, double Weight)>> Stages { get; init; }

    /// <summary>What this family saves after each stage and how it resumes from it; null for a family that does neither. Set it and the family declares <see cref="Recipes.MusicConstraints.Stages"/>.</summary>
    internal StageSchema? StageSchema { get; init; }

    /// <summary>Finds the local file of a decoder the family lists by name (<see cref="Recipes.MusicConstraints.Decoders"/>), fetching it when it is not there; null when the family lists none.</summary>
    internal Func<string, CancellationToken, Task<string>>? FetchDecoderAsync { get; init; }

    /// <summary>The bytes of device weights a resume at the named stage needs, when that is less than the whole checkpoint; null counts the checkpoint.</summary>
    internal Func<string, long?>? ResumeFootprintBytes { get; init; }
}
