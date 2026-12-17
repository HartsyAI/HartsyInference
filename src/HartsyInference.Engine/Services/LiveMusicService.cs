using HartsyInference.Core.Backends;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Audio.LiveMusic;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Live music streams. The service owns what every model shares (one resident runner per model folder in the engine's audio
/// runtime, the switch and eviction checks of a load, the lease that locks and gates each call); the model half sits behind
/// <see cref="ILiveMusicModelFamily"/> and <see cref="ILiveMusicRunner"/>.</summary>
public sealed class LiveMusicService : ILiveMusicService
{
    private readonly InferenceEngine _engine;
    private readonly ILiveMusicModelFamily _family;

    internal LiveMusicService(InferenceEngine engine, ILiveMusicModelFamily? family = null)
    {
        _engine = engine;
        _family = family ?? new MagentaRtLiveMusicFamily();
    }

    /// <inheritdoc/>
    public async Task<ILiveMusicSession> OpenAsync(ModelSpec spec, LiveMusicRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        string folder = _family.ResolveFolder(spec);
        AudioRuntime runtime = _engine.AudioRuntime;
        IBackend backend = _engine.Backend;
        return await runtime.OpenLeaseAsync(backend, runtime.LiveMusic, folder,
            ct => Task.Run(() => _family.Load(folder, backend), ct),
            runner =>
            {
                ILiveMusicSession inner = runner.Open(backend, request);
                try
                {
                    return new LiveMusicLease(runtime, folder, inner, backend);
                }
                catch
                {
                    inner.Dispose();
                    throw;
                }
            },
            cancel, estimateWeightBytes: () => _family.EstimateWeightBytes(folder)).ConfigureAwait(false);
    }
}
