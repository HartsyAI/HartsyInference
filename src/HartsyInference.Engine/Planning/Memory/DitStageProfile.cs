using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Placement;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>A stage in executor order. Device is a stable physical key, repeated for aliases. Raw free
/// determines the executor's cuts. Available includes physical limits, headroom and pending claims.</summary>
internal readonly record struct DitStageDevice(string Device, long? RawFreeBytes, long? AvailableBytes);

/// <summary>The consecutive denoiser blocks assigned to a single execution stage.</summary>
/// <param name="Device">The physical backend key. The same device may execute several stages.</param>
/// <param name="StartBlock">Zero-based index of the first block in this stage.</param>
/// <param name="EndBlock">Exclusive upper bound of the block range.</param>
/// <param name="WeightBytes">Resident weights for this range, including the shared projections on stage zero.</param>
public readonly record struct DitStageRange(string Device, int StartBlock, int EndBlock, long WeightBytes);

/// <summary>Combined memory demand of all DiT stages assigned to one physical device.</summary>
/// <param name="Device">The physical backend key shared by the ranges on this device.</param>
/// <param name="WeightBytes">The resident weight floor across all assigned stages.</param>
/// <param name="RequiredBytes">Weights plus concurrent work, or null when the workspace is unverified.</param>
/// <param name="AvailableBytes">Usable free bytes after reserves and pending claims, or null when unknown.</param>
public readonly record struct DitStageBudget(string Device, long WeightBytes, long? RequiredBytes, long? AvailableBytes);

/// <summary>Per-device feasibility of the resident sharded denoiser, independent of encoder and decode phases.</summary>
/// <param name="Stages">Block ranges in execution order, empty if the cuts cannot be determined.</param>
/// <param name="Devices">One aggregate budget per participating physical device.</param>
/// <param name="Failure">A confirmed deficit, or null if no deficit was established.</param>
/// <param name="Unknown">The reason a full execution fit could not be established, or null when conclusive.</param>
public sealed record DitStagePlan(IReadOnlyList<DitStageRange> Stages, IReadOnlyList<DitStageBudget> Devices,
    string? Failure, string? Unknown)
{
    /// <summary>True only when the denoiser's weights and working memory fit every device.</summary>
    public bool Fits => Failure is null && Unknown is null;
}

/// <summary>Qwen-Image v1 resident DiT stages. ControlNet disables this executor. LoRA merges, quantized
/// representations, fused QKV layouts and the Layered variant need separate accounting.</summary>
internal sealed class DitStageProfile
{
    private readonly long[] _blockBytes;
    internal long SharedBytes { get; }
    internal int BlockCount => _blockBytes.Length;

    internal DitStageProfile(long sharedBytes, IReadOnlyList<long> blockBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(sharedBytes);
        ArgumentNullException.ThrowIfNull(blockBytes);
        if (blockBytes.Count == 0 || blockBytes.Any(static bytes => bytes <= 0))
            throw new ArgumentException("Each DiT block needs a positive resident size.", nameof(blockBytes));
        _blockBytes = [.. blockBytes];
        SharedBytes = sharedBytes;
    }

    /// <summary>Use the real transformer's preload enumerators on lazy shape-only tensors. The only
    /// conversions on this subset are the text RMS norm and the four Q/K norms per block.</summary>
    internal static DitStageProfile? Read(string familyId, CheckpointHeader header)
    {
        if (!string.Equals(familyId, "qwen-image", StringComparison.OrdinalIgnoreCase)
            || header.Format != ModelFormat.SafeTensors || QwenImage21CheckpointConverter.MatchesByKeys([.. header.Descriptors.Keys]))
            return null;

        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        try
        {
            foreach ((string name, SafeTensorDescriptor source) in header.Descriptors)
            {
                DType dtype = source.DType;
                if (dtype != DType.F16 && dtype != DType.BF16 && dtype != DType.F32) return null;
                if (source.ByteLength <= 0 || source.ByteLength != Tensor.ComputeByteSize(source.Shape, dtype)) return null;
                // QwenImageCheckpointConverter strips this optional prefix. Any layout needing a
                // split, fold or additional tower will fail the complete-key check below.
                string key = name.StartsWith("transformer.", StringComparison.Ordinal) ? name["transformer.".Length..] : name;
                if (weights.ContainsKey(key)) return null;
                bool norm = key == "txt_norm.weight" || key.Contains(".attn.norm_", StringComparison.Ordinal);
                weights.Add(key, new Tensor(source.Shape, norm ? DType.F32 : dtype));
            }

            using QwenImageTransformer transformer = new(QwenImageConfig.V1);
            transformer.LoadWeights(weights);
            HashSet<Tensor> remaining = new(weights.Values, ReferenceEqualityComparer.Instance);
            if (transformer.EnumerateWeights().Any(weight => !remaining.Remove(weight)) || remaining.Count != 0)
                return null;
            long shared = DitShardPlanner.SumWeightBytes(transformer.EnumerateSharedWeights());
            long[] blocks = new long[transformer.BlockCount];
            for (int i = 0; i < blocks.Length; i++)
                blocks[i] = DitShardPlanner.SumWeightBytes(transformer.EnumerateBlockRangeWeights(i, i + 1));
            return new DitStageProfile(shared, blocks);
        }
        catch (KeyNotFoundException)
        {
            // Incomplete shard or a layout outside the direct v1 projection keys.
            return null;
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    /// <summary>Mirror QwenImageRecipe's count split and QwenImagePipeline's asymmetric resident preload.
    /// The transformer runs the stages sequentially. Supply a verified per-device upper bound for all
    /// non-weight allocations, including handoff overlap, or omit it to evaluate only the weight floor.</summary>
    internal DitStagePlan Plan(IReadOnlyList<DitStageDevice> stages, long? activationBytes = null)
    {
        ArgumentNullException.ThrowIfNull(stages);
        if (activationBytes < 0) throw new ArgumentOutOfRangeException(nameof(activationBytes));
        if (stages.Count < 2 || stages.Count > BlockCount)
            return new([], [], null, $"Cannot split {BlockCount} DiT blocks across {stages.Count} stages.");
        Dictionary<string, int> shares = new(StringComparer.Ordinal);
        Dictionary<string, DitStageDevice> snapshots = new(StringComparer.Ordinal);
        foreach (DitStageDevice stage in stages)
        {
            if (string.IsNullOrWhiteSpace(stage.Device) || stage.RawFreeBytes is null or < 0)
                return new([], [], null, $"Free VRAM is unknown for DiT stage {stage.Device}.");
            if (snapshots.TryGetValue(stage.Device, out DitStageDevice previous) && previous != stage)
                return new([], [], null, $"Repeated DiT stages on {stage.Device} need one consistent VRAM reading.");
            snapshots[stage.Device] = stage;
            shares[stage.Device] = shares.GetValueOrDefault(stage.Device) + 1;
        }

        long[] cuts = [.. stages.Select(stage => stage.RawFreeBytes!.Value / shares[stage.Device])];
        IReadOnlyList<int> counts = PlacementPlanner.DitSplitPlan(cuts, BlockCount, SharedBytes);
        List<DitStageRange> ranges = [];
        Dictionary<string, long> resident = new(StringComparer.Ordinal);
        int start = 0;
        for (int i = 0; i < stages.Count; i++)
        {
            int end = start + counts[i];
            long bytes = i == 0 ? SharedBytes : 0;
            for (int block = start; block < end; block++) bytes = checked(bytes + _blockBytes[block]);
            string key = stages[i].Device;
            ranges.Add(new DitStageRange(key, start, end, bytes));
            resident[key] = checked(resident.GetValueOrDefault(key) + bytes);
            start = end;
        }

        List<DitStageBudget> devices = [];
        string? failure = null, unknown = null;
        foreach ((string key, long bytes) in resident)
        {
            DitStageDevice snapshot = snapshots[key];
            long? available = snapshot.AvailableBytes is long room && room >= 0 ? Math.Min(room, snapshot.RawFreeBytes!.Value) : null;
            long? required = checked(bytes + activationBytes);
            devices.Add(new DitStageBudget(key, bytes, required, available));
            if (available is not long free)
                unknown ??= $"Usable VRAM is unknown for DiT stages on {key}.";
            else if ((required ?? bytes) > free)
            {
                long need = required ?? bytes;
                string phase = required is null ? "resident weights" : "denoising";
                failure ??= $"DiT {phase} on {key} needs {Size(need)}. {Size(free)} available. Free {Size(need - free)} more.";
            }
        }
        if (activationBytes is null)
            unknown ??= "DiT weight ranges are known. Per-stage activation and transfer peaks are unverified.";
        return new(ranges, devices, failure, failure is null ? unknown : null);
    }

    private static string Size(long bytes) => bytes < (1L << 20) ? $"{bytes:N0} B" : $"{bytes / (double)(1L << 20):N1} MiB";
}
