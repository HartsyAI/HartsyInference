using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Dinov2;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Standalone DINOv3 GELU encoders, one image at native resolution. Only the CPU peak is profiled.</summary>
internal sealed class Dinov3MemoryProfile
{
    // Allow for native allocation rounding, tensor metadata and CPU dispatch outside the tensor shapes.
    private const long AllocatorMargin = 4L << 20;
    private readonly long _borrowedBytes;
    private readonly bool _conversionPeak;

    private Dinov3MemoryProfile(long mapped, long borrowed, long owned, Dinov2Preset preset)
    {
        Preset = preset;
        MappedBytes = mapped;
        OwnedBytes = owned;
        _borrowedBytes = borrowed;
        WorkingBytes = Workspace(preset) + AllocatorMargin;
        long conversion = mapped - borrowed + AllocatorMargin;
        _conversionPeak = conversion > WorkingBytes;

        // The encoder stays loaded. Folding two phases with the same weights would duplicate them on a keep policy.
        Estimate = new MemoryEstimate
        {
            FamilyId = preset.Name[(preset.Name.LastIndexOf('/') + 1)..],
            Accuracy = MemoryEstimateAccuracy.Recipe,
            Phases = [new MemoryPhase(MemoryComponent.Stage, borrowed + owned, Math.Max(conversion, WorkingBytes), 0, false)],
        };
    }

    /// <summary>The same validated dimensions drive both the workspace and the loaded encoder.</summary>
    internal Dinov2Preset Preset { get; }

    /// <summary>File bytes consumed by the encoder, including sources that become reclaimable after conversion.</summary>
    internal long MappedBytes { get; }

    /// <summary>Persistent anonymous F32 copies created by the loader.</summary>
    internal long OwnedBytes { get; }

    /// <summary>Incremental anonymous bytes needed for a forward pass.</summary>
    internal long WorkingBytes { get; }

    /// <summary>Maximum physical demand across conversion and embedding, including the cached weights.</summary>
    internal long PeakBytes => Estimate.PeakResidentBytes;

    /// <summary>Resident weights and maximum transient demand for the primary CPU stage.</summary>
    internal MemoryEstimate Estimate { get; }

    /// <summary>Inspects a candidate file without mapping its weights.</summary>
    internal static Dinov3MemoryProfile Read(string path) => Read(SafeTensorHeaderReader.Read(path).Tensors);

    /// <summary>Inspects the exact mapping the encoder will consume.</summary>
    internal static Dinov3MemoryProfile Read(SafeTensorsLoader loader)
    {
        ArgumentNullException.ThrowIfNull(loader);
        return Read(loader.Descriptors);
    }

    /// <summary>A local HF checkpoint can identify a smaller plain GELU tower. A named model still checks its preset.</summary>
    internal static Dinov3MemoryProfile Read(IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors)
    {
        (long mapped, long borrowed, long owned) = Inspect(descriptors, null, "Standalone embedding",
            "ViT-S/16, ViT-B/16 or ViT-L/16", out Dinov2Preset preset);
        return new Dinov3MemoryProfile(mapped, borrowed, owned, preset);
    }

    /// <summary>Uses the encoder's own key, preset and shape checks on lazy tensors without reading any weight data.
    /// Consumers with different forward passes share only the weight accounting.</summary>
    internal static (long Mapped, long Borrowed, long Owned) ReadWeights(
        IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors, Dinov2Preset expected, string family, string variant) =>
        Inspect(descriptors, expected, family, variant, out _);

    private static (long Mapped, long Borrowed, long Owned) Inspect(
        IReadOnlyDictionary<string, SafeTensorDescriptor> descriptors, Dinov2Preset? expected, string family, string variant,
        out Dinov2Preset preset)
    {
        ArgumentNullException.ThrowIfNull(descriptors);
        Dictionary<string, Tensor> shapes = new(StringComparer.Ordinal);
        Dictionary<Tensor, SafeTensorDescriptor> sources = [];
        try
        {
            foreach ((string name, SafeTensorDescriptor source) in descriptors)
            {
                // SafeTensorsLoader accepts header stubs, but the CPU kernels need complete extents.
                if (source.ByteLength != Tensor.ComputeByteSize(source.Shape, source.DType))
                    throw new InvalidDataException($"DINOv3 tensor '{name}' has an invalid byte length.");
                if (name == "embeddings.register_tokens" && source.Shape.Rank < 2
                    || name is ("embeddings.cls_token" or "embeddings.patch_embeddings.weight") && source.Shape.Rank == 0)
                    throw new InvalidDataException($"DINOv3 tensor '{name}' cannot identify a preset with shape {source.Shape}.");
                SafeTensorDTypes.ThrowIfNotMaterialisable(source.DType, name, family);
                Tensor shape = new(source.Shape, DType.F32);
                shapes.Add(name, shape);
                sources.Add(shape, source);
            }

            preset = Dinov2Preset.FromDinov3Weights(shapes, (expected ?? Dinov2Preset.V3Large16).ImageSize);
            if (expected is null
                ? preset != Dinov2Preset.V3Small16 && preset != Dinov2Preset.V3Base16 && preset != Dinov2Preset.V3Large16
                : preset != expected)
                throw new NotSupportedException($"{family} requires DINOv3 {variant}. This checkpoint is {preset.Name}.");

            using Dinov3VisionEncoder encoder = new(preset);
            encoder.LoadWeights(shapes);
            bool smaller = expected is null && preset != Dinov2Preset.V3Large16;
            long mapped = 0, borrowed = 0, owned = 0;
            foreach (Tensor weight in encoder.EnumerateWeights())
            {
                SafeTensorDescriptor source = sources[weight];
                mapped = checked(mapped + source.ByteLength);
                if (source.DType == DType.F32)
                    borrowed = checked(borrowed + source.ByteLength);
                else if (source.DType == DType.F16 || source.DType == DType.BF16
                    || !smaller && (source.DType.IsFloatingPoint || source.DType == DType.F64))
                    owned = checked(owned + Tensor.ComputeByteSize(source.Shape, DType.F32));
                else
                    throw new NotSupportedException($"DINOv3 cannot verify '{source.Name}' in {source.DType}.");
                sources.Remove(weight);
            }
            // Do not accept unknown projections, extra blocks or quantization sidecars on the new paths.
            if (smaller)
                foreach (SafeTensorDescriptor unused in sources.Values)
                    if (unused.Name != "embeddings.mask_token")
                        throw new NotSupportedException($"Unexpected DINOv3 {preset.Name} tensor '{unused.Name}'.");
            return (mapped, borrowed, owned);
        }
        finally
        {
            foreach (Tensor tensor in shapes.Values) tensor.Dispose();
        }
    }

    /// <summary>On reuse the converted copies stay resident, but their source bytes are reclaimable.</summary>
    internal MemoryEstimate EstimateFor(bool cached) => cached && _conversionPeak
        ? Estimate with { Phases = [new MemoryPhase(MemoryComponent.Stage, _borrowedBytes + OwnedBytes, WorkingBytes, 0, false)] }
        : Estimate;

    /// <summary>Judges a snapshot with pending reservations already removed. A cache hit does not relax an explicit cap.</summary>
    internal MemoryFit Assess(HostMemoryReading machine, MemoryPolicy limits, VramTier tier, bool cached, bool requireCommit)
    {
        ArgumentNullException.ThrowIfNull(limits);
        HostMemoryEstimate host = Demand(cached);
        MemoryEstimate estimate = EstimateFor(cached);
        long? room = Room(machine, limits);
        long? cap = limits.RamLimitBytes;
        long commit = Commit(cached);
        string phase = !cached && _conversionPeak ? "conversion" : "embedding";

        MemoryFit Result(MemoryFitVerdict verdict, string reason) => new()
        {
            Verdict = verdict, EffectiveTier = tier, Estimate = estimate, Reason = reason,
            CapacityBytes = Math.Min(room ?? 0, cap ?? long.MaxValue),
            Host = new HostMemoryFit
            {
                Verdict = verdict switch
                {
                    MemoryFitVerdict.Resident => HostMemoryVerdict.Fits,
                    MemoryFitVerdict.Infeasible => HostMemoryVerdict.Infeasible,
                    _ => HostMemoryVerdict.Unknown,
                },
                TotalBytes = machine.TotalBytes, Estimate = host, Reason = reason,
            },
        };

        if (cap is long maximum && estimate.PeakResidentBytes > maximum)
            return Result(MemoryFitVerdict.Infeasible, Shortfall(phase, "RAM limit", estimate.PeakResidentBytes, maximum, "Raise the limit by"));
        if (room is long free && host.TotalBytes > free)
            return Result(MemoryFitVerdict.Infeasible, Shortfall(phase, "physical RAM", host.TotalBytes, free, "Free"));
        if (machine.AvailableCommitBytes is long available && commit > available)
            return Result(MemoryFitVerdict.Infeasible, Shortfall("embedding", "commit", commit, available, "Free"));
        if (room is null || requireCommit && machine.AvailableCommitBytes is null)
        {
            string resource = room is null ? "physical RAM" : "commit";
            return Result(MemoryFitVerdict.Unknown, $"Available {resource} is unknown. Cannot verify DINOv3 CPU admission.");
        }
        return Result(MemoryFitVerdict.Resident,
            $"DINOv3 on CPU. Peak {phase} needs {Size(host.TotalBytes)} physical RAM. Embedding needs {Size(commit)} commit.");
    }

    /// <summary>Claims against raw readings. Mapped pages consume physical room but no anonymous commit.</summary>
    internal IReadOnlyList<MemoryClaim> Claims(HostMemoryReading machine, MemoryPolicy limits, bool cached)
    {
        ArgumentNullException.ThrowIfNull(limits);
        MemoryClaim host = new("host", Demand(cached).TotalBytes, Room(machine, limits));
        return machine.AvailableCommitBytes is long free
            ? [host, new MemoryClaim("commit", Commit(cached), free)] : [host];
    }

    /// <summary>Only the mapped views and forward workspace can still fault in after conversion.</summary>
    internal void RecheckForward(MemoryReservation lease, HostMemoryReading machine, MemoryPolicy limits, bool requireCommit)
    {
        if (Room(machine, limits) is null || requireCommit && machine.AvailableCommitBytes is null)
        {
            string resource = Room(machine, limits) is null ? "physical RAM" : "commit";
            throw new HartsyInferenceException($"Available {resource} is unknown. Cannot verify DINOv3 CPU admission.");
        }
        foreach (MemoryClaim claim in Claims(machine, limits, cached: true))
            lease.Recheck(claim.Resource, claim.AvailableBytes);
    }

    private static long Workspace(Dinov2Preset preset)
    {
        long tokens = preset.SequenceLength, width = preset.HiddenSize;
        long pixels = 3L * preset.ImageSize * preset.ImageSize;
        long hidden = tokens * width;
        long rope = 2 * tokens * (width / preset.NumHeads);
        // Patch convolution's im2col and projection are gone before the transformer starts.
        long patch = 2 * pixels + 2 * hidden;
        // Residual, norm, Q/K/V and output. At most one score row per query and head.
        long attention = 6 * hidden + preset.NumHeads * tokens * tokens;
        // Dinov3Layer keeps x, r1 and n2 alongside both GELU operands.
        long mlp = 3 * hidden + 2 * tokens * preset.IntermediateSize;
        return sizeof(float) * Math.Max(patch, pixels + rope + Math.Max(attention, mlp));
    }

    private HostMemoryEstimate Demand(bool cached)
    {
        bool converting = _conversionPeak && !cached;
        long owned = cached ? 0 : OwnedBytes;
        long mapped = converting ? MappedBytes : _borrowedBytes;
        long work = converting ? AllocatorMargin : WorkingBytes;
        return new HostMemoryEstimate
        {
            Declared = true, OwnedBytes = owned + work, MappedBytes = mapped,
            Parts = [new HostMemoryPart("DINOv3 weights", owned, mapped, Firm: true),
                new HostMemoryPart(converting ? "conversion" : "embedding", work, 0)],
        };
    }

    private long Commit(bool cached) => (cached ? 0 : OwnedBytes) + WorkingBytes;

    private static long? Room(HostMemoryReading machine, MemoryPolicy limits) =>
        machine.LoadRoom(limits.AllowsStorage) is long room ? Math.Max(0, room - (limits.RamReserveBytes ?? 0)) : null;

    private static string Shortfall(string phase, string resource, long required, long available, string action) =>
        resource == "RAM limit"
            ? $"DINOv3 CPU {phase} needs {Size(required)}. The RAM limit is {Size(available)}. {action} {Size(required - available)}."
            : $"DINOv3 CPU {phase} needs {Size(required)} of {resource}. {Size(available)} is available. {action} {Size(required - available)}.";

    private static string Size(long bytes) => bytes < 1L << 20 ? $"{bytes:N0} B" : $"{bytes / 1048576.0:N2} MiB";
}
