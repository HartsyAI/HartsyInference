using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.LLM.Maxwell;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One CPU logit row is a minimum even for a single-token response. The rest of the decoder
/// has separate lifetimes. The service checks actual rows again at projection, including batched decode.</summary>
internal sealed record MaxwellCpuMemory(long ProjectionBytes, long MappedHeadBytes)
{
    internal static MaxwellCpuMemory? Read(HfCheckpointInfo info)
    {
        string single = Path.Combine(info.Root, "model.safetensors");
        bool indexed = File.Exists(Path.Combine(info.Root, HfCheckpointDirectory.IndexFileName));
        if (!indexed && !File.Exists(single)) return null;
        using ShardedSafeTensorSet set = indexed ? ShardedSafeTensorSet.OpenIndex(info.Root)
            : ShardedSafeTensorSet.OpenFiles([single]);
        if (!set.Inventory.TryGetValue(MaxwellWeightNames.LmHead, out TensorLocation? weight)
            || weight.Shape.Rank != 2 || weight.Shape[0] is <= 0 or > int.MaxValue || weight.Shape[1] is <= 0 or > int.MaxValue)
            return null;
        int vocab = (int)weight.Shape[0], width = (int)weight.Shape[1];
        MaxwellConfig config = MaxwellConfig.Parse(File.ReadAllText(info.ConfigPath));
        if (vocab != config.VocabSize || width != config.HiddenSize) return null;
        long bytes = MaxwellModel.GenerationProjectionBytes(vocab, width, 1, weight.DType);
        return new MaxwellCpuMemory(bytes, weight.ByteLength);
    }

    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy limits, VramTier tier, bool cached)
    {
        HostMemoryEstimate estimate = new()
        {
            OwnedBytes = ProjectionBytes, StagedBytes = ProjectionBytes, MappedBytes = MappedHeadBytes, Declared = false,
            Parts = [new HostMemoryPart("Maxwell CPU output projection", ProjectionBytes, MappedHeadBytes, true)],
        };
        string reason = "Maxwell CPU projection minimum for one row. The full prefill, cache and generation peaks are unknown.";
        if (machine.LoadRoom(allowStorage: true) is null) reason += " Available RAM is unknown.";
        MemoryFit fit = RecipeMemoryAdmission.PreviewHostLoad(machine, limits, tier, estimate, reason, cached, ProjectionBytes);
        if (fit.Verdict != MemoryFitVerdict.Infeasible) return fit;
        string failure = $"Maxwell CPU projection. {fit.Reason}";
        return fit with { Reason = failure, Host = fit.Host! with { Reason = failure } };
    }

    internal static MemoryReservation Reserve(Func<HostMemoryReading> probe, long bytes, string phase, CancellationToken cancel)
    {
        try
        {
            return MemoryReservation.AcquireHost(probe, bytes, cancel);
        }
        catch (OutOfHostMemoryException failure)
        {
            throw new OutOfHostMemoryException($"Maxwell CPU {phase}. {failure.Message}", failure.RequiredBytes,
                failure.TotalBytes, failure.AvailableBytes ?? 0) { BlockedByReservation = failure.BlockedByReservation };
        }
    }
}
