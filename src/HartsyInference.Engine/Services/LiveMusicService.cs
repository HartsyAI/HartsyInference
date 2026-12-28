using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Cuda;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Audio.LiveMusic;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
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
    public void Validate(ModelSpec spec, LiveMusicRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        Resolve(spec, request.Memory).Family.ValidateControls(request);
    }

    private (ILiveMusicModelFamily Family, MemoryPolicy Memory) Resolve(ModelSpec spec, MemoryPolicy? requested)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ILiveMusicModelFamily family = _families.FirstOrDefault(f => f.Handles(spec))
            ?? throw new NotSupportedException($"'{spec.Requested}' is not a live music model.");
        MemoryPolicy memory = _engine.ResolvePrimaryMemory(requested);
        // Even a token-only opening can switch to a text style on this same lease.
        if (!memory.AllowsCpuCompute)
            throw new NotSupportedException("Live music requires CPU computation for text style changes and codec processing. Allow CPU computation to open a session.");
        AudioPlacement.Validate(_engine, memory, supportsLayerSharding: false);
        if (memory.Retention == "unload")
            throw new NotSupportedException("A live music session pins its runner. Use automatic retention or keep.");
        return (family, memory);
    }

    // All three Fill implementations write F32 histories through the host pointer before any frames run.
    private AudioHostWindow Window() => new(_engine.HostMemoryProbe, static profile => profile, supportsGpu: true);

    internal MemoryFit PreviewMemory(ModelSpec spec, MemoryPolicy? requested, VramTier tier)
    {
        MemoryFit Unknown(string reason) => new() { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = reason };
        try
        {
            (ILiveMusicModelFamily family, MemoryPolicy memory) = Resolve(spec, requested);
            string folder = family.ResolveFolder(spec);
            bool gpu = _engine.PrimaryIsGpu;
            string device = gpu ? BackendFactory.CanonicalDeviceKey(_engine.PlacementSelector) : "cpu";
            using AudioHostWindow window = Window();
            AudioRuntime runtime = _engine.AudioRuntime;
            AudioJob job = new(runtime.LiveMusic, folder)
            {
                Memory = memory, ReadProfile = () => family.ReadProfile(folder), HostWindow = window,
            };
            if (runtime.PreviewWeights(job, out AudioLoadProfile? profile, out long reclaimable) is not { } state)
                return Unknown("Audio is busy. Preview again after the current request finishes.");
            if (profile is null)
                return Unknown(PrimaryModelAdmission.MissingProfile(Modality.LiveMusic));

            bool cuda = gpu && BackendFactory.Kind(device) == "cuda";
            LiveMusicFrameWindow frame = LiveMusicFrameWindow.For(profile, gpu, cuda);
            string source = state.Cached ? "Cached" : "Cold";
            string reason = $"{source} LiveMusic on {device} needs at least {MemoryReservation.Size(profile.RequiredHostBytes(state.Cached))} "
                + "additional private RAM at open.";
            if (frame.HostBytes > 0) reason += $" The first frame checks another {MemoryReservation.Size(frame.HostBytes)} of private RAM.";
            if (frame.DeviceBytes > 0) reason += $" The first frame checks {MemoryReservation.Size(frame.DeviceBytes)} on {device}, including the history reserve.";
            reason += " Text style processing, temporary workspace and waveform buffers are outside this minimum.";
            if (gpu) reason += $" Preload candidates total {MemoryReservation.Size(profile.DeviceWeightBytes)}. The GPU peak is unknown.";
            MemoryFit host = AudioHostPreview.Assess("live-music", profile, state.Cached, reclaimable, _engine.HostMemoryProbe(), tier,
                reason, device: device);
            if (host.Audio is { } plan)
                host = host with { Audio = plan with { FirstFrameHostBytes = frame.HostBytes, FirstFrameDeviceBytes = frame.DeviceBytes } };
            if (!gpu || host.Verdict == MemoryFitVerdict.Infeasible) return host;
            long? available = null;
            if (cuda && CudaTopology.ProbeDevice(BackendFactory.ParseOrdinal(device)) is { TotalMemoryBytes: > 0 } adapter)
                available = Math.Clamp(Math.Min(adapter.FreeMemoryBytes, adapter.PhysicalFreeBytes ?? long.MaxValue), 0, adapter.TotalMemoryBytes);
            return LiveMusicDeviceWindow.Preview(host, profile, available, LiveMusicDeviceWindow.StreamingHeadroom(cuda, memory));
        }
        catch (NotSupportedException error)
        {
            return Unknown(error.Message);
        }
        catch (Exception error) when (error is HartsyInferenceException or InvalidDataException or IOException or UnauthorizedAccessException)
        {
            return Unknown("LiveMusic needs a readable local checkpoint and decoder with matching tensor tables.");
        }
    }

    /// <inheritdoc/>
    public async Task<ILiveMusicSession> OpenAsync(ModelSpec spec, LiveMusicRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancel.ThrowIfCancellationRequested();
        (ILiveMusicModelFamily family, MemoryPolicy memory) = Resolve(spec, request.Memory);
        family.ValidateControls(request);
        string folder = family.ResolveFolder(spec);
        AudioRuntime runtime = _engine.AudioRuntime;
        IBackend backend = _engine.Backend;
        AudioHostWindow window = Window();
        LiveMusicDeviceWindow? device = backend.Device.IsGpu ? new(backend, cancel) : null;
        return await runtime.OpenLeaseAsync(backend, runtime.LiveMusic, folder,
            ct => Task.Run(() => window.BeforePublish(family.Load(folder, backend, window, device)), ct),
            runner =>
            {
                ILiveMusicSession inner = runner.Open(backend, request);
                try
                {
                    LiveMusicFrameWindow frame = LiveMusicFrameWindow.For(window.Weights, backend.Device.IsGpu, backend.Device.IsCuda);
                    return new LiveMusicLease(runtime, folder, inner, backend, frame);
                }
                catch
                {
                    inner.Dispose();
                    throw;
                }
            },
            cancel, estimateWeightBytes: () => family.EstimateWeightBytes(folder), memory: memory,
            readProfile: () => family.ReadProfile(folder), hostWindow: window, sessionDevice: device).ConfigureAwait(false);
    }
}
