using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Live music: a stream that makes audio frame by frame for as long as the caller asks and takes style changes while it runs.</summary>
public interface ILiveMusicService
{
    /// <summary>Checks placement before model acquisition. Does not open a session or read the weights.</summary>
    void Validate(ModelSpec spec, LiveMusicRequest request) { }

    /// <summary>Loads the model behind <paramref name="spec"/> (or reuses it) and opens a stream on it.</summary>
    Task<ILiveMusicSession> OpenAsync(ModelSpec spec, LiveMusicRequest request, CancellationToken cancel = default);
}
