using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Matting.BiRefNet;

namespace HartsyInference.Engine.Services;

public sealed partial class VisionService
{
    private readonly SemaphoreSlim _biRefNetGate = new(1, 1);
    private readonly Dictionary<(string Path, BiRefNetInputSize Size), BiRefNetEntry> _biRefNetCpu = new();

    private sealed record BiRefNetEntry(BiRefNetMatter Matter, SafeTensorsLoader Mapping, BiRefNetHostProfile? Profile,
        (long Length, DateTime Written) Stamp) : IDisposable
    {
        public void Dispose()
        {
            try { Matter.Dispose(); }
            finally { Mapping.Dispose(); }
        }
    }

    private void ReleaseBiRefNetCpu()
    {
        _biRefNetGate.Wait();
        try
        {
            foreach (BiRefNetEntry entry in _biRefNetCpu.Values) entry.Dispose();
            _biRefNetCpu.Clear();
        }
        finally { _biRefNetGate.Release(); }
    }

    private static (long Length, DateTime Written) BiRefNetStamp(string path)
    {
        FileInfo file = new(path);
        return (file.Length, file.LastWriteTimeUtc);
    }

    // Open the mapping once. The cold caller keeps it for loading only if admission succeeds.
    private BiRefNetEntry? InspectBiRefNet(string path, BiRefNetInputSize size, SafeTensorsLoader mapping,
        out BiRefNetHostProfile? profile, out (long Length, DateTime Written) stamp)
    {
        stamp = BiRefNetStamp(path);
        if (_biRefNetCpu.TryGetValue((path, size), out BiRefNetEntry? cached) && cached.Stamp == stamp)
        {
            profile = cached.Profile;
            return cached;
        }
        try
        {
            mapping.Load(path);
            profile = BiRefNetHostProfile.Read(mapping, stamp.Length);
        }
        catch (Exception ex) when (ex is InvalidDataException or OverflowException or KeyNotFoundException or IndexOutOfRangeException
            or InvalidOperationException || ex.GetType() == typeof(HartsyInferenceException))
        {
            throw new HartsyInferenceException("Invalid BiRefNet tensor table or layout. Check the selected checkpoint.", ex);
        }
        if (stamp != BiRefNetStamp(path))
            throw new IOException("The BiRefNet checkpoint changed while opening it. Retry with a stable file.");
        return null;
    }

    internal MemoryFit? AssessBiRefNet(ModelSpec spec, MemoryEstimateRequest request, CancellationToken cancel)
    {
        if (!IsBiRefNet(spec) || !StandaloneRunsOnCpu(request.Memory, request.Vram) || Backend is not CpuBackend)
            return null;
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, request.Memory, preview: true, vram: request.Vram, profiledCpu: true);
        if (request.Batch != 1 || request.Frames is > 1)
            throw new NotSupportedException("BiRefNet takes a single image per request.");
        VramTier tier = VramPolicyRegistry.Resolve(Backend, null).Tier;
        if (spec.LocalPath is not string path || !File.Exists(path))
            return Unknown("The local BiRefNet checkpoint is missing. No weight or generation peak is available.");
        BiRefNetInputSize size = BiRefNetCatalog.InputSizeOf(spec.Catalog!.Id);
        _biRefNetGate.Wait(cancel);
        try
        {
            using SafeTensorsLoader mapping = new();
            BiRefNetEntry? cached = InspectBiRefNet(path, size, mapping, out BiRefNetHostProfile? profile, out _);
            if (profile is null) return Unknown("No CPU memory profile for these BiRefNet weight types.");
            BiRefNetCpuProfile plan = BiRefNetCpuProfile.Plan(profile.Value, size, request.Width, request.Height,
                cached is not null, request.VisionMode ?? VisionMode.Matting);
            MemoryFit fit = plan.Preview(_engine.HostMemoryProbe(), MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory), tier);
            if (request.VisionMode is not null) return fit;
            string reason = fit.Reason + " Assumed matting. Background removal also allocates a full-size RGB composite.";
            return fit with { Reason = reason, Host = fit.Host! with { Reason = reason } };
        }
        finally { _biRefNetGate.Release(); }

        MemoryFit Unknown(string reason) => new() { Verdict = MemoryFitVerdict.Unknown, EffectiveTier = tier, Reason = reason };
    }

    /// <summary>Keep the mapping and its F32 views together. Serialize admission, forward and release,
    /// so a preview or a refused replacement never evicts the entry that another call is using.</summary>
    private VisionResult RunBiRefNetCpu(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        string path = RequirePath(spec, spec.Catalog!.Id);
        BiRefNetInputSize size = BiRefNetCatalog.InputSizeOf(spec.Catalog!.Id);
        MemoryPolicy policy = MemoryPolicy.Resolve(_engine.MemoryPolicy, request.Memory);
        ImageData image = request.Image;
        _biRefNetGate.Wait(cancel);
        try
        {
            SafeTensorsLoader? mapping = new();
            BiRefNetEntry? active = null;
            bool cached = false, completed = false;
            MemoryReservation? lease = null;
            try
            {
                active = InspectBiRefNet(path, size, mapping, out BiRefNetHostProfile? profile, out (long, DateTime) stamp);
                cached = active is not null;
                if (profile is null && BiRefNetCpuProfile.RequiresProfile(policy))
                    throw new NotSupportedException("No CPU memory profile for these BiRefNet weight types.");
                BiRefNetCpuProfile? plan = profile is { } weights
                    ? BiRefNetCpuProfile.Plan(weights, size, image.Width, image.Height, cached, request.Mode) : null;
                lease = plan?.Reserve(_engine.HostMemoryProbe(), policy, cancel);
                cancel.ThrowIfCancellationRequested();
                if (active is null)
                {
                    active = new BiRefNetEntry(new BiRefNetMatter(size), mapping, profile, stamp);
                    mapping = null;
                    active.Matter.LoadWeights(BiRefNetCheckpointConverter.Convert(active.Mapping.GetAllTensors()));
                }
                cancel.ThrowIfCancellationRequested();
                plan?.RecheckForward(lease!, _engine.HostMemoryProbe());
                float[] alpha = active.Matter.Matte(Backend, image.Rgb, image.Width, image.Height);
                cancel.ThrowIfCancellationRequested();
                VisionResult result = request.Mode == VisionMode.Matting ? MattingResult(image, alpha) : BackgroundResult(image, alpha);
                if (!cached)
                {
                    if (_biRefNetCpu.Remove((path, size), out BiRefNetEntry? stale)) stale.Dispose();
                    if (policy.Retention != "unload") _biRefNetCpu.Add((path, size), active);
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
                        if (cached) _biRefNetCpu.Remove((path, size));
                        active?.Dispose();
                    }
                }
                finally { lease?.Dispose(); }
            }
        }
        finally { _biRefNetGate.Release(); }
    }
}
