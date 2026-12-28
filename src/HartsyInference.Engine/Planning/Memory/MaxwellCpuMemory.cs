using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Maxwell;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>One CPU logit row is a minimum even for a single-token response. The rest of the decoder
/// has separate lifetimes. The service checks actual rows again at projection, including batched decode.</summary>
internal sealed record MaxwellCpuMemory(long ProjectionBytes, long MappedHeadBytes)
{
    internal static MaxwellCpuMemory Read(HfCheckpointInfo info)
    {
        string single = Path.Combine(info.Root, "model.safetensors");
        bool indexed = File.Exists(Path.Combine(info.Root, HfCheckpointDirectory.IndexFileName));
        if (!indexed && !File.Exists(single))
            throw new HartsyInferenceException("Maxwell requires model.safetensors or a model.safetensors.index.json shard index.");
        using ShardedSafeTensorSet set = indexed ? ShardedSafeTensorSet.OpenIndex(info.Root)
            : ShardedSafeTensorSet.OpenFiles([single]);
        MaxwellConfig config = MaxwellConfig.Parse(File.ReadAllText(info.ConfigPath));
        if (!set.Inventory.TryGetValue(MaxwellWeightNames.LmHead, out TensorLocation? weight))
            throw new HartsyInferenceException($"Maxwell is missing '{MaxwellWeightNames.LmHead}'. Check the output shard and index.");
        if (weight.Shape.Rank != 2 || weight.Shape[0] != config.VocabSize || weight.Shape[1] != config.HiddenSize)
            throw new HartsyInferenceException($"Maxwell requires '{MaxwellWeightNames.LmHead}' to have shape [{config.VocabSize}, {config.HiddenSize}].");
        long mapped = weight.ByteLength;
        if (weight.DType == DType.F8E4M3)
        {
            const string key = MaxwellWeightNames.LmHead + MaxwellWeightNames.ScaleSuffix;
            long block = config.Fp8Block > 0 ? config.Fp8Block : Fp8BlockF32Codec.DefaultBlock;
            long rows = (config.VocabSize + block - 1) / block, cols = (config.HiddenSize + block - 1) / block;
            if (!set.Inventory.TryGetValue(key, out TensorLocation? scale) || scale.DType != DType.F32
                || scale.Shape.Rank != 2 || scale.Shape[0] != rows || scale.Shape[1] != cols)
                throw new HartsyInferenceException($"Maxwell requires the F32 block scale '{key}' with shape [{rows}, {cols}].");
            mapped = checked(mapped + scale.ByteLength);
        }
        long bytes = MaxwellModel.GenerationProjectionBytes(config.VocabSize, config.HiddenSize, 1, weight.DType);
        return new MaxwellCpuMemory(bytes, mapped);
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
