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
    private sealed record Dinov3Entry(Dinov3VisionEncoder Encoder, SafeTensorsLoader Mapping, Dinov3MemoryProfile? Profile) : IDisposable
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

    internal MemoryEstimate Dinov3Estimate(string path)
    {
        lock (_dinov3Lock)
            return _dinov3Cache.GetValueOrDefault(path)?.Profile?.EstimateFor(cached: true) ?? Dinov3MemoryProfile.Read(path).Estimate;
    }

    internal MemoryFit AssessDinov3(string path, MemoryPolicy policy, CancellationToken cancel)
    {
        lock (_dinov3Lock)
        {
            cancel.ThrowIfCancellationRequested();
            Dinov3MemoryProfile? loaded = _dinov3Cache.GetValueOrDefault(path)?.Profile;
            return Assess(loaded ?? Dinov3MemoryProfile.Read(path), policy, loaded is not null, HostMemoryReading.Read());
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
    private float[] EmbedDinov3(string path, VisionRequest request, CancellationToken cancel)
    {
        lock (_dinov3Lock)
        {
            cancel.ThrowIfCancellationRequested();
            IBackend backend = Backend;
            PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory, vram: request.Vram, profiledCpu: backend.Device.IsCpu);
            MemoryPolicy policy = MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory);
            Dinov3Entry? entry = _dinov3Cache.GetValueOrDefault(path);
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
                }
                Dinov3MemoryProfile? profile = entry?.Profile;
                if (backend.Device.IsCpu)
                {
                    profile ??= Dinov3MemoryProfile.Read(mapping!);
                    HostMemoryReading raw = HostMemoryReading.Read();
                    MemoryFit fit = Assess(profile, policy, cached, raw);
                    if (fit.Verdict is MemoryFitVerdict.Infeasible or MemoryFitVerdict.Unknown)
                        throw new HartsyInferenceException(fit.Reason);
                    lease = MemoryReservation.Acquire(profile.Claims(raw, policy, cached), cancel);
                }
                if (entry is null)
                {
                    cancel.ThrowIfCancellationRequested();
                    entry = LoadDinov3(mapping!, profile);
                    mapping = null;
                    if (profile is not null)
                    {
                        // The conversion peak has ended. Keep only the forward charges pending.
                        long forward = profile.EstimateFor(cached: true).PeakResidentBytes - profile.OwnedBytes;
                        lease!.Materialized("host", profile.PeakBytes - forward);
                        lease.Materialized("commit", profile.OwnedBytes);
                    }
                }
                cancel.ThrowIfCancellationRequested();
                float[] result;
                using (DeviceGate.Acquire(backend, cancel))
                {
                    profile?.RecheckForward(lease!, HostMemoryReading.Read(), policy, OperatingSystem.IsWindows());
                    result = EncodeDinov3(backend, entry.Encoder, request.Image, cancel);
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

    private static Dinov3Entry LoadDinov3(SafeTensorsLoader loader, Dinov3MemoryProfile? profile)
    {
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        Dinov2Preset expected = Dinov2Preset.V3Large16;
        Dinov2Preset preset = Dinov2Preset.FromDinov3Weights(weights, expected.ImageSize);
        if (preset != expected)
            throw new NotSupportedException($"{Dinov3Id} requires DINOv3 ViT-L/16. This checkpoint is {preset.Name}.");
        Dinov3VisionEncoder encoder = new(preset);
        try
        {
            encoder.LoadWeights(weights);
            return new Dinov3Entry(encoder, loader, profile);
        }
        catch
        {
            encoder.Dispose();
            throw;
        }
    }
}
