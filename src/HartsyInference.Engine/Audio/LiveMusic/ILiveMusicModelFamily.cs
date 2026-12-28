using HartsyInference.Core.Backends;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary>A family of live music models that <see cref="Services.LiveMusicService"/> can load: where its files are, how big its
/// weights are, and how to build it.</summary>
internal interface ILiveMusicModelFamily
{
    /// <summary>Whether this family serves <paramref name="spec"/>: its catalogue row, or a bare path.</summary>
    bool Handles(ModelSpec spec);

    /// <summary>Check sampling and any supplied style tokens without loading a checkpoint or text encoder.</summary>
    void ValidateControls(LiveMusicRequest request) { }

    /// <summary>The model folder <paramref name="spec"/> names; it is also the runner's cache key.</summary>
    string ResolveFolder(ModelSpec spec);

    /// <summary>Bytes of the weights the backend will hold, for the switch check; zero when unknown.</summary>
    long EstimateWeightBytes(string folder);

    /// <summary>Private allocations and device preload bytes from local headers. Null means unprofiled.</summary>
    AudioLoadProfile? ReadProfile(string folder) => null;

    /// <summary>Loads the model in <paramref name="folder"/>; its weights stay on <paramref name="backend"/> until it is disposed.</summary>
    ILiveMusicRunner Load(string folder, IBackend backend, AudioHostWindow window, LiveMusicDeviceWindow? device = null);
}
