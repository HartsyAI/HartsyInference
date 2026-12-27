using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Engine.Services;

public sealed partial class VisionService
{
    private readonly SemaphoreSlim _da3Gate = new(1, 1);
    private readonly Dictionary<(string Path, bool SingleView), Da3Entry> _da3Cache = new();

    private sealed record Da3Entry(IBackend Backend, IDisposable Model, SafeTensorsLoader Mapping, Da3HostProfile? Profile,
        (long Length, DateTime Written) Stamp) : IDisposable
    {
        public (int Width, int Height)? CachedPositionGrid => Model is Da3SingleViewModel mono
            ? mono.CachedPositionGrid : ((Da3Model)Model).CachedPositionGrid;

        public void Dispose()
        {
            try
            {
                if (Backend.Device.IsGpu)
                {
                    using IDisposable gate = DeviceGate.Acquire(Backend);
                    Backend.FreeWeights(Model is Da3SingleViewModel mono ? mono.EnumerateWeights() : ((Da3Model)Model).EnumerateWeights());
                }
            }
            finally
            {
                try { Model.Dispose(); }
                finally { Mapping.Dispose(); }
            }
        }
    }

    private static (long Length, DateTime Written) Da3Stamp(string path)
    {
        FileInfo file = new(path);
        return (file.Length, file.LastWriteTimeUtc);
    }

    private static Da3HostProfile? ReadDa3(string path, SafeTensorsLoader? mapping = null)
    {
        try
        {
            if (mapping is null) return Da3HostProfile.Read(path);
            mapping.Load(path);
            return Da3HostProfile.Read(mapping);
        }
        catch (Exception error) when (error is InvalidDataException or OverflowException or EndOfStreamException
            || error.GetType() == typeof(HartsyInferenceException))
        {
            throw new HartsyInferenceException("Invalid DA3 checkpoint header, tensor layout or payload. "
                + "Verify the complete safetensors file and the selected model.", error);
        }
    }

    internal MemoryFit? AssessDa3(ModelSpec spec, MemoryEstimateRequest request, CancellationToken cancel)
    {
        if (spec.LocalPath is not string path || !File.Exists(path)
            || spec.Catalog is null && !path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            return null;
        bool single = IsDepthAnything3SingleView(spec);
        if (!single && !IsDepthAnything3(spec)) return null;
        if (!StandaloneRunsOnCpu(request.Memory, request.Vram) || Backend is not CpuBackend) return null;
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory, preview: true, vram: request.Vram, profiledCpu: true);
        if (request.Frames is > 1)
            throw new NotSupportedException("Depth Anything 3 takes images. Specify joint views as batch, without video frames.");
        _da3Gate.Wait(cancel);
        try
        {
            cancel.ThrowIfCancellationRequested();
            Da3Entry? entry = _da3Cache.GetValueOrDefault((path, single));
            if (entry is not null && entry.Stamp != Da3Stamp(path)) entry = null;
            Da3HostProfile? weights = entry is null ? ReadDa3(path) : entry.Profile;
            if (weights is null) return null;
            Da3CpuProfile plan = PlanDa3(weights.Value, single, request.Width, request.Height, request.Batch, entry);
            return plan.Preview(_engine.HostMemoryProbe(), MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory),
                VramPolicyRegistry.Resolve(Backend, null).Tier);
        }
        finally { _da3Gate.Release(); }
    }

    private static Da3CpuProfile PlanDa3(Da3HostProfile weights, bool single, int width, int height, int views, Da3Entry? entry)
    {
        if (weights.SingleView != single)
            throw new ArgumentException("The DA3 checkpoint layout does not match the selected single-view or any-view model.");
        return Da3CpuProfile.Plan(weights, width, height, views, entry is not null, entry?.CachedPositionGrid);
    }

    /// <summary>Keep the mapping alive through inference and serialize use of mutable interpolation caches.
    /// Only publish a new model after a successful forward. A refused warm request leaves its entry alone.</summary>
    private TResult RunDa3<TResult>(string path, bool single, ImageData source, int views, MemoryPolicy? memory,
        CancellationToken cancel, Func<IDisposable, IBackend, TResult> forward)
    {
        _da3Gate.Wait(cancel);
        try
        {
            cancel.ThrowIfCancellationRequested();
            IBackend backend = Backend;
            MemoryPolicy policy = MemoryPolicy.Resolve(_engine.MemoryPolicy, memory);
            Da3Entry? entry = _da3Cache.GetValueOrDefault((path, single));
            (long Length, DateTime Written) stamp = Da3Stamp(path);
            if (entry is not null && entry.Stamp != stamp) entry = null;
            bool cached = entry is not null, completed = false;
            SafeTensorsLoader? mapping = null;
            MemoryReservation? lease = null;
            try
            {
                Da3HostProfile? weights = entry?.Profile;
                if (entry is null)
                {
                    mapping = new SafeTensorsLoader();
                    // Validate payload extents for every backend before exposing borrowed tensor pointers.
                    Da3HostProfile? header = ReadDa3(path, mapping);
                    if (Da3Stamp(path) != stamp)
                        throw new HartsyInferenceException("The DA3 checkpoint changed while opening it. Retry with the completed file.");
                    if (backend is CpuBackend) weights = header;
                }
                PrimaryModelAdmission.Validate(_engine, Modality.Vision, memory, profiledCpu: weights is not null);
                Da3CpuProfile? plan = weights is { } profile
                    ? PlanDa3(profile, single, source.Width, source.Height, views, entry) : null;
                lease = plan?.Reserve(_engine.HostMemoryProbe(), policy, cancel);
                if (entry is null)
                {
                    cancel.ThrowIfCancellationRequested();
                    entry = LoadDa3(backend, mapping!, weights, single, stamp);
                    mapping = null;
                }
                TResult result;
                using (DeviceGate.Acquire(backend, cancel))
                {
                    cancel.ThrowIfCancellationRequested();
                    plan?.RecheckForward(lease!, _engine.HostMemoryProbe());
                    result = forward(entry.Model, backend);
                }
                if (!cached)
                {
                    // A replaced checkpoint stays usable by its previous owner until a successful
                    // replacement. Never close its mapping on a failed admission or during preview.
                    if (_da3Cache.Remove((path, single), out Da3Entry? stale)) stale.Dispose();
                    if (policy.Retention != "unload") _da3Cache.Add((path, single), entry);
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
                        if (cached) _da3Cache.Remove((path, single));
                        entry?.Dispose();
                    }
                }
                finally { lease?.Dispose(); }
            }
        }
        finally { _da3Gate.Release(); }
    }

    private static Da3Entry LoadDa3(IBackend backend, SafeTensorsLoader mapping, Da3HostProfile? profile, bool single,
        (long Length, DateTime Written) stamp)
    {
        IReadOnlyDictionary<string, Tensor> weights = mapping.GetAllTensors();
        Da3Preset preset = profile?.Preset ?? Da3Preset.FromWeights(weights);
        IDisposable model = single ? new Da3SingleViewModel(preset) : new Da3Model(preset);
        try
        {
            if (model is Da3SingleViewModel mono) mono.LoadWeights(weights);
            else ((Da3Model)model).LoadWeights(weights);
            Logs.Info($"[Vision] Depth Anything 3 {preset.Name} loaded");
            return new Da3Entry(backend, model, mapping, profile, stamp);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }
}
