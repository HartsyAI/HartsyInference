using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Dinov2;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Engine.Services;

public sealed partial class VisionService
{
    /// <summary>F32 views borrow the mapping until all encoder storage has been released.</summary>
    private sealed record Dinov3Entry(Dinov3VisionEncoder Encoder, SafeTensorsLoader Mapping, Dinov3MemoryProfile Profile,
        (long Length, DateTime Written) Stamp) : IDisposable
    {
        public void Dispose()
        {
            try { Encoder.Dispose(); }
            finally { Mapping.Dispose(); }
        }
    }

    internal bool HasDinov3Profile(ModelSpec spec, MemoryEstimateRequest request)
    {
        if (!IsDinov3Embedding(spec) || !StandaloneRunsOnCpu(request.Memory, request.Vram) || !File.Exists(spec.LocalPath))
            return false;
        if (request.Batch != 1 || request.Frames is > 1)
            throw new NotSupportedException("DINOv3 embeds a single image per request.");
        return true;
    }

    /// <summary>Validate the selector and policy before opening any lazy backend. Only the CPU path
    /// supports per-request unload and the standalone model's byte profile.</summary>
    private bool StandaloneRunsOnCpu(MemoryPolicy? memory, VramOverrides? vram)
    {
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, memory, preview: true, deferBackend: true, vram: vram, profiledCpu: true);
        return BackendFactory.Kind(_engine.BackendSelector) is not ("cuda" or "vulkan") && Backend.Device.IsCpu;
    }

    private static (long Length, DateTime Written) Dinov3Stamp(string path)
    {
        FileInfo file = new(path);
        return (file.Length, file.LastWriteTimeUtc);
    }

    /// <summary>A path detected as DINOv3 can supply a smaller encoder, even under the CLI's default clip selector.
    /// A request for the catalog ViT-L/16 must still match it, including on a warm hit.</summary>
    internal static Dinov3MemoryProfile SelectDinov3(ModelSpec spec, Dinov3MemoryProfile profile)
    {
        if (string.Equals(spec.Catalog?.Id ?? spec.Requested, Dinov3Id, StringComparison.OrdinalIgnoreCase)
            && profile.Preset != Dinov2Preset.V3Large16)
            throw new NotSupportedException($"{Dinov3Id} requires DINOv3 ViT-L/16. This checkpoint is {profile.Preset.Name}.");
        return profile;
    }

    private (Dinov3MemoryProfile Profile, bool Cached) PreviewDinov3(ModelSpec spec)
    {
        string path = spec.LocalPath!;
        Dinov3Entry? loaded = _dinov3Cache.GetValueOrDefault(path);
        if (loaded is not null && loaded.Stamp != Dinov3Stamp(path)) loaded = null;
        return (SelectDinov3(spec, loaded?.Profile ?? Dinov3MemoryProfile.Read(path)), loaded is not null);
    }

    internal MemoryEstimate Dinov3Estimate(ModelSpec spec)
    {
        lock (_dinov3Lock)
        {
            (Dinov3MemoryProfile profile, bool cached) = PreviewDinov3(spec);
            return profile.EstimateFor(cached);
        }
    }

    internal MemoryFit AssessDinov3(ModelSpec spec, MemoryPolicy policy, CancellationToken cancel)
    {
        lock (_dinov3Lock)
        {
            cancel.ThrowIfCancellationRequested();
            (Dinov3MemoryProfile profile, bool cached) = PreviewDinov3(spec);
            return Assess(profile, policy, cached, _engine.HostMemoryProbe());
        }
    }

    private MemoryFit Assess(Dinov3MemoryProfile profile, MemoryPolicy policy, bool cached, HostMemoryReading raw)
    {
        HostMemoryReading available = raw with
        {
            AvailableBytes = MemoryReservation.Available("host", raw.AvailableBytes),
            AnonymousRoomBytes = MemoryReservation.Available("host", raw.AnonymousRoomBytes),
            AvailableCommitBytes = MemoryReservation.Available("commit", raw.AvailableCommitBytes),
        };
        return profile.Assess(available, policy, VramPolicyRegistry.Resolve(Backend, null).Tier, cached, OperatingSystem.IsWindows());
    }

    /// <summary>Use one open mapping for the CPU header check and the actual weights. Keep the per-model
    /// lock across the forward pass, without holding the shared vision cache lock at the device gate.</summary>
    private float[] EmbedDinov3(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        lock (_dinov3Lock)
        {
            cancel.ThrowIfCancellationRequested();
            IBackend backend = Backend;
            PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory, vram: request.Vram, profiledCpu: backend.Device.IsCpu);
            MemoryPolicy policy = MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory);
            string path = spec.LocalPath!;
            (long Length, DateTime Written) stamp = Dinov3Stamp(path);
            Dinov3Entry? entry = _dinov3Cache.GetValueOrDefault(path);
            Dinov3Entry? stale = entry is not null && entry.Stamp != stamp ? entry : null;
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
                    if (stamp != Dinov3Stamp(path))
                        throw new HartsyInferenceException("The DINOv3 checkpoint changed while opening it. Retry with the completed file.");
                }
                // GPU execution also widens mapped tensors on the host. Validate their spans before taking any views.
                Dinov3MemoryProfile profile = SelectDinov3(spec, entry?.Profile ?? Dinov3MemoryProfile.Read(mapping!));
                if (backend.Device.IsCpu)
                {
                    HostMemoryReading raw = _engine.HostMemoryProbe();
                    MemoryFit fit = Assess(profile, policy, cached, raw);
                    if (fit.Verdict is MemoryFitVerdict.Infeasible or MemoryFitVerdict.Unknown)
                        throw new HartsyInferenceException(fit.Reason);
                    lease = MemoryReservation.Acquire(profile.Claims(raw, policy, cached), cancel);
                }
                if (entry is null)
                {
                    cancel.ThrowIfCancellationRequested();
                    entry = LoadDinov3(mapping!, profile, stamp);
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
                        profile.RecheckForward(lease, _engine.HostMemoryProbe(), policy, OperatingSystem.IsWindows());
                    result = EncodeDinov3(backend, entry.Encoder, request.Image, cancel);
                    if (stale is not null && backend.Device.IsGpu) backend.FreeWeights(stale.Encoder.EnumerateWeights());
                }
                if (stale is not null)
                {
                    lock (_embedLock) _dinov3Cache.Remove(path);
                    stale.Dispose();
                }
                if (!cached && policy.Retention != "unload")
                {
                    lock (_embedLock) _dinov3Cache.Add(path, entry);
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
                            lock (_embedLock) _dinov3Cache.Remove(path);
                        }
                        entry?.Dispose();
                    }
                }
                finally { lease?.Dispose(); }
            }
        }
    }

    private static float[] EncodeDinov3(IBackend backend, Dinov3VisionEncoder encoder, ImageData image, CancellationToken cancel)
    {
        Dinov2ImagePreprocessor preprocessor = new(encoder.Preset.ImageSize);
        using Tensor pixels = preprocessor.Preprocess(image.Rgb, image.Width, image.Height);
        using Tensor hidden = encoder.Encode(backend, pixels);
        backend.Sync();
        cancel.ThrowIfCancellationRequested();
        return PoolImageCls(hidden);
    }

    private static Dinov3Entry LoadDinov3(SafeTensorsLoader loader, Dinov3MemoryProfile profile, (long Length, DateTime Written) stamp)
    {
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        Dinov3VisionEncoder encoder = new(profile.Preset);
        try
        {
            encoder.LoadWeights(weights);
            return new Dinov3Entry(encoder, loader, profile, stamp);
        }
        catch
        {
            encoder.Dispose();
            throw;
        }
    }
}
