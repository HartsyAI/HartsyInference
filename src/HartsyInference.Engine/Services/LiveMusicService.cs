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
    /// <summary>The families the engine knows, tried in order; a new live music model adds its family here.</summary>
    private static readonly ILiveMusicModelFamily[] KnownFamilies = [new MagentaRtLiveMusicFamily()];

    private readonly InferenceEngine _engine;
    private readonly ILiveMusicModelFamily[] _families;

    internal LiveMusicService(InferenceEngine engine, params ILiveMusicModelFamily[] families)
    {
        _engine = engine;
        _families = families.Length > 0 ? families : KnownFamilies;
    }

    /// <inheritdoc/>
    public async Task<ILiveMusicSession> OpenAsync(ModelSpec spec, LiveMusicRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        ILiveMusicModelFamily family = _families.FirstOrDefault(f => f.Handles(spec))
            ?? throw new NotSupportedException($"'{spec.Requested}' is not a live music model.");
        string folder = family.ResolveFolder(spec);
        AudioRuntime runtime = _engine.AudioRuntime;
        IBackend backend = _engine.Backend;
        return await runtime.OpenLeaseAsync(backend, runtime.LiveMusic, folder,
            ct => Task.Run(() => family.Load(folder, backend), ct),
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
            cancel, estimateWeightBytes: () => family.EstimateWeightBytes(folder)).ConfigureAwait(false);
    }
}
