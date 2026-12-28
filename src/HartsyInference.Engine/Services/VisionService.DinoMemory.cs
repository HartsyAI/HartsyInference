using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Services;

public sealed partial class VisionService
{
    private readonly SemaphoreSlim _dinoGate = new(1, 1);
    private readonly Dictionary<string, DinoEntry> _dinoCache = new(StringComparer.Ordinal);

    /// <summary>F32 views borrow the mapping until all encoder storage has been released.</summary>
    private sealed record DinoEntry(IDinoVisionEncoder Encoder, SafeTensorsLoader? Mapping, DinoMemoryProfile Profile,
        VisionCheckpointStamp Stamp) : IDisposable
    {
        // Engine teardown releases promoted device copies in its own bounded sweep. Never queue
        // behind a sibling job to drop a mapping, especially after cancellation in the device queue.
        public void Dispose()
        {
            try { Encoder.Dispose(); }
            finally { Mapping?.Dispose(); }
        }
    }

    /// <summary>Validate the selector and policy before opening any lazy backend. Only the CPU path
    /// supports per-request unload and the standalone model's byte profile.</summary>
    private bool StandaloneRunsOnCpu(MemoryPolicy? memory, VramOverrides? vram)
    {
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, memory, preview: true, deferBackend: true, vram: vram, profiledCpu: true);
        return BackendFactory.Kind(_engine.BackendSelector) is not ("cuda" or "vulkan") && Backend.Device.IsCpu;
    }

    /// <summary>A path detected as DINOv3 can supply a smaller encoder, even under the CLI's default clip selector.
    /// A request for the catalog ViT-L/16 must still match it, including on a warm hit.</summary>
    internal static DinoMemoryProfile SelectDinov3(ModelSpec spec, DinoMemoryProfile profile)
    {
        if (string.Equals(spec.Catalog?.Id ?? spec.Requested, Dinov3Id, StringComparison.OrdinalIgnoreCase)
            && profile.Preset != Dinov2Preset.V3Large16)
            throw new NotSupportedException($"{Dinov3Id} requires DINOv3 ViT-L/16. This checkpoint is {profile.Preset.Name}.");
        return profile;
    }

    /// <summary>Source dimensions are validated before the native-size resize. No input-size tensor is allocated.</summary>
    internal MemoryFit? AssessDino(ModelSpec spec, MemoryEstimateRequest request, CancellationToken cancel)
    {
        if (DinoEmbedding(spec) is not { } family) return null;
        if (request.Batch != 1 || request.Frames is > 1)
            throw new NotSupportedException($"{family} embeds a single image per request.");
        if (request.Width is < 1 or > VisionRequestValidator.MaxSide || request.Height is < 1 or > VisionRequestValidator.MaxSide)
            throw new ArgumentException($"Each image side must be 1 to {VisionRequestValidator.MaxSide} pixels.");
        if (!StandaloneRunsOnCpu(request.Memory, request.Vram) || !File.Exists(spec.LocalPath)) return null;
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory, preview: true, vram: request.Vram, profiledCpu: true);
        MemoryPolicy policy = MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory);
        _dinoGate.Wait(cancel);
        try
        {
            string path = spec.LocalPath;
            bool v3 = family == "DINOv3";
            DinoEntry? loaded = _dinoCache.GetValueOrDefault(path);
            if (loaded is not null && (loaded.Stamp != VisionCheckpointStamp.Read(path) || loaded.Profile.Preset.UsesRotaryPositionEmbedding != v3))
                loaded = null;
            DinoMemoryProfile profile = loaded?.Profile ?? DinoMemoryProfile.Read(SafeTensorHeaderReader.Read(path).Tensors, v3);
            profile = SelectDinov3(spec, profile);
            (HostMemoryReading raw, HostMemoryReading available) = MemoryReservation.SampleHost(_engine.HostMemoryProbe, cancel);
            return Assess(profile, policy, loaded is not null, raw, available);
        }
        finally { _dinoGate.Release(); }
    }

    private MemoryFit Assess(DinoMemoryProfile profile, MemoryPolicy policy, bool cached, HostMemoryReading raw,
        HostMemoryReading available)
    {
        VramTier tier = VramPolicyRegistry.Resolve(Backend, null).Tier;
        bool requireCommit = OperatingSystem.IsWindows();
        MemoryFit fit = profile.Assess(available, policy, tier, cached, requireCommit);
        if (fit.Host?.ImageEmbedding is not { Shortfall: { } shortage } budget || raw == available
            || profile.Assess(raw, policy, tier, cached, requireCommit).Verdict != MemoryFitVerdict.Resident)
            return fit;
        string reason = fit.Reason + " Waiting for pending reservations to clear would also cover this request.";
        return fit with
        {
            Reason = reason,
            Host = fit.Host with
            {
                Reason = reason, ImageEmbedding = budget with { Shortfall = shortage with { BlockedByReservation = true } },
            },
        };
    }

    /// <summary>Use one open mapping for the CPU header check and the actual weights. Keep the per-model
    /// lock across the forward pass, without holding the shared vision cache lock at the device gate.</summary>
    private float[] EmbedDino(ModelSpec spec, VisionRequest request, CancellationToken cancel, bool v3)
    {
        _dinoGate.Wait(cancel);
        try
        {
            cancel.ThrowIfCancellationRequested();
            IBackend backend = Backend;
            PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory, vram: request.Vram, profiledCpu: backend.Device.IsCpu);
            MemoryPolicy policy = MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory);
            string path = spec.LocalPath!;
            VisionCheckpointStamp stamp = VisionCheckpointStamp.Read(path);
            DinoEntry? entry = _dinoCache.GetValueOrDefault(path);
            DinoEntry? stale = entry is not null && (entry.Stamp != stamp || entry.Profile.Preset.UsesRotaryPositionEmbedding != v3)
                ? entry : null;
            if (stale is not null) entry = null;
            bool cached = entry is not null;
            bool completed = false;
            SafeTensorsLoader? mapping = null;
            MemoryReservation? lease = null;
            try
            {
                if (!cached)
                {
                    mapping = new SafeTensorsLoader();
                    mapping.Load(path);
                    if (stamp != VisionCheckpointStamp.Read(path))
                        throw new HartsyInferenceException("The DINO checkpoint changed while opening it. Retry with the completed file.");
                }
                // GPU execution also widens mapped tensors on the host. Validate their spans before taking any views.
                DinoMemoryProfile profile = SelectDinov3(spec, entry?.Profile ?? DinoMemoryProfile.Read(mapping!.Descriptors, v3));
                bool cpu = backend.Device.IsCpu;
                if (cpu)
                {
                    (HostMemoryReading raw, HostMemoryReading available) = MemoryReservation.SampleHost(_engine.HostMemoryProbe, cancel);
                    MemoryFit fit = Assess(profile, policy, cached, raw, available);
                    if (fit.Host?.ImageEmbedding?.Shortfall is { } shortage)
                        throw new OutOfHostMemoryException(fit.Reason, shortage.RequiredBytes, raw.TotalBytes ?? 0, shortage.AvailableBytes)
                        {
                            BlockedByReservation = shortage.BlockedByReservation,
                        };
                    if (fit.Verdict != MemoryFitVerdict.Resident) throw new HartsyInferenceException(fit.Reason);
                    lease = MemoryReservation.Acquire(profile.Claims(raw, policy, cached), cancel);
                }
                if (entry is null)
                {
                    cancel.ThrowIfCancellationRequested();
                    if (lease is not null)
                        profile.Recheck(lease, _engine.HostMemoryProbe, policy, OperatingSystem.IsWindows(), cancel);
                    entry = LoadDino(mapping!, profile, stamp, cpu);
                    mapping = null;
                    if (lease is not null)
                    {
                        // The conversion peak has ended. Keep only the forward charges pending.
                        long forward = profile.EstimateFor(cached: true).PeakResidentBytes - profile.OwnedBytes;
                        lease.Materialized("host", profile.PeakBytes - forward);
                        lease.Materialized("commit", profile.OwnedBytes);
                    }
                }
                cancel.ThrowIfCancellationRequested();
                float[] result;
                using (DeviceGate.Acquire(backend, cancel))
                {
                    if (lease is not null)
                        profile.Recheck(lease, _engine.HostMemoryProbe, policy, OperatingSystem.IsWindows(), cancel);
                    cancel.ThrowIfCancellationRequested();
                    try
                    {
                        result = EncodeDino(backend, entry.Encoder, request.Image, cancel);
                        if (stale is not null && backend.Device.IsGpu)
                            backend.FreeWeights(stale.Encoder.EnumerateWeights());
                    }
                    catch
                    {
                        // A cold failure never enters the cache. Release any promoted weights under
                        // this gate, before the host owner closes the file and frees its conversions.
                        if (!cached && backend.Device.IsGpu)
                            backend.FreeWeights(entry.Encoder.EnumerateWeights());
                        throw;
                    }
                }
                if (stale is not null)
                {
                    lock (_embedLock) _dinoCache.Remove(path);
                    stale.Dispose();
                }
                if (!cached && policy.Retention != "unload")
                {
                    lock (_embedLock) _dinoCache.Add(path, entry);
                }
                completed = true;
                return result;
            }
            finally
            {
                try
                {
                    mapping?.Dispose();
                    if (completed ? policy.Retention == "unload" : !cached)
                    {
                        if (cached)
                        {
                            lock (_embedLock) _dinoCache.Remove(path);
                        }
                        entry?.Dispose();
                    }
                }
                finally { lease?.Dispose(); }
            }
        }
        finally { _dinoGate.Release(); }
    }

    private static float[] EncodeDino(IBackend backend, IDinoVisionEncoder encoder, ImageData image, CancellationToken cancel)
    {
        Dinov2ImagePreprocessor preprocessor = new(encoder.Preset.ImageSize);
        using Tensor pixels = preprocessor.Preprocess(image.Rgb, image.Width, image.Height);
        cancel.ThrowIfCancellationRequested();
        using Tensor hidden = encoder.Encode(backend, pixels);
        backend.Sync();
        cancel.ThrowIfCancellationRequested();
        return PoolImageCls(hidden);
    }

    private static DinoEntry LoadDino(SafeTensorsLoader loader, DinoMemoryProfile profile,
        VisionCheckpointStamp stamp, bool cpu)
    {
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        if (profile.HubLayout)
            weights = Dinov2HubKeys.Remap(weights, "", profile.Preset, requireF32: true);
        IDinoVisionEncoder encoder = profile.CreateEncoder();
        try
        {
            encoder.LoadWeights(weights);
            if (cpu && encoder is Dinov2VisionEncoder && profile.FullyConverted)
            {
                // Half inputs are now independent F32 copies. Confirm ownership before closing the
                // source and let the pre-forward host probe measure any pages the OS actually freed.
                if (encoder.EnumerateWeights().Any(static weight => weight.OwnedHostBytes == 0))
                    throw new InvalidDataException("DINOv2 retained a borrowed weight after full conversion.");
                loader.Dispose();
                return new DinoEntry(encoder, null, profile, stamp);
            }
            return new DinoEntry(encoder, loader, profile, stamp);
        }
        catch
        {
            encoder.Dispose();
            throw;
        }
    }
}
