using HartsyInference.Core.Backends;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary>A loaded live music model: weights resident on one backend, streams opened on it.</summary>
internal interface ILiveMusicRunner : IDisposable
{
    /// <summary>Opens a stream on <paramref name="backend"/>. The stream is not locked or gated; <see cref="LiveMusicLease"/> does that.</summary>
    ILiveMusicSession Open(IBackend backend, LiveMusicRequest request);
}
