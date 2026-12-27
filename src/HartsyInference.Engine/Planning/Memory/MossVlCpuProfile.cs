using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Models.MossVl;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Mandatory CPU decoder copies, not a bound on the vision tower or generation workspace.</summary>
internal sealed record MossVlCpuProfile(long Widened, long Fused)
{
    private long Minimum => checked(Widened + Fused);

    internal HostMemoryEstimate Estimate => new()
    {
        OwnedBytes = Minimum, StagedBytes = Minimum, MappedBytes = 0, Declared = false,
        Parts =
        [
            new HostMemoryPart("MOSS-VL decoder F32 copies", Widened, 0, true),
            new HostMemoryPart("MOSS-VL fused projections", Fused, 0, true),
        ],
    };

    /// <summary>MossVlTextDecoder.Build retains every widened projection while GenericTransformer
    /// adds its F32 fusions. Only count mapped text keys, never a derived cache or the vision trunk.</summary>
    internal static MossVlCpuProfile? Read(string path)
    {
        using GgufLoader probe = new();
        probe.Load(path, reuseHeaders: true);
        if (probe.Metadata.GetString("general.architecture") != MossVlConfig.ModelType
            || !probe.Descriptors.ContainsKey("token_embd.weight") || !probe.Descriptors.ContainsKey("output.weight")
            || !probe.Descriptors.ContainsKey("mm.separator.weight")) return null;

        // MossVlModel.Open prefers the sibling config over the GGUF for the layer limit and cross blocks.
        int layers = probe.Metadata.GetInteger("moss_vl.block_count");
        IReadOnlySet<int>? cross = probe.Metadata.GetIntegerArray("moss_vl.cross_layer_indexes")?.ToHashSet();
        string config = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!, "config.json");
        if (File.Exists(config))
        {
            using JsonDocument json = JsonDocument.Parse(File.ReadAllText(config));
            MossVlConfig model = MossVlConfig.FromJson(json.RootElement);
            layers = model.Text.NumLayers;
            cross = model.Text.CrossAttnLayers;
        }
        if (layers < 1 || layers > probe.Descriptors.Count) return null;

        IGgufKeyMapper mapper = GgufModelLoader.ResolveMapping(probe).Mapper;
        long widened = 0, fused = 0;
        Dictionary<string, long> projections = new(StringComparer.Ordinal);
        foreach (GgufTensorDescriptor tensor in probe.Descriptors.Values)
        {
            if (!tensor.DType.IsQuantized) continue;
            string? target = mapper.MapKey(tensor.Name);
            if (target is null) continue;
            long bytes = DType.F32.ComputeByteCount(tensor.Shape.ElementCount);
            if (WeightCastProfile.TryLayer(tensor.Name, out int layer, out _))
            {
                if (layer >= layers) continue;
                if (tensor.Shape.Rank == 2 && cross is not null && !cross.Contains(layer))
                    projections.Add(tensor.Name, bytes);
            }
            else if (target is not ("model.language_model.embed_tokens.weight" or "model.language_model.norm.weight"
                or "lm_head.weight" or "model.separator_token")) continue;
            widened = checked(widened + bytes);
        }
        // No projections are fused across modalities. On ordinary blocks, only count complete
        // groups widened to F32, even if their mixed GGUF source formats differed.
        for (int layer = 0; layer < layers; layer++)
        {
            string prefix = $"blk.{layer}.";
            if (projections.TryGetValue(prefix + "attn_q.weight", out long q)
                && projections.TryGetValue(prefix + "attn_k.weight", out long k)
                && projections.TryGetValue(prefix + "attn_v.weight", out long v))
                fused = checked(fused + q + k + v);
            if (projections.TryGetValue(prefix + "ffn_gate.weight", out long gate)
                && projections.TryGetValue(prefix + "ffn_up.weight", out long up))
                fused = checked(fused + gate + up);
        }
        return widened > 0 ? new MossVlCpuProfile(widened, fused) : null;
    }

    private string Explanation => $"MOSS-VL CPU decoder copies need at least {MemoryReservation.Size(Minimum)}. "
        + "The vision tower and generation workspace are unprofiled. The full host RAM peak is unknown.";

    private static string Refusal(string reason) =>
        $"MOSS-VL CPU decoder copies alone exceed the budget. {char.ToUpperInvariant(reason[0])}{reason[1..]}";

    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy policy, VramTier tier)
    {
        MemoryFit fit = RecipeMemoryAdmission.PreviewHostLoad(machine, policy, tier, Estimate, Explanation);
        if (fit.Verdict != MemoryFitVerdict.Infeasible) return fit;
        string reason = Refusal(fit.Reason);
        return fit with { Reason = reason, Host = fit.Host! with { Reason = reason } };
    }

    internal static MemoryReservation? Reserve(string path, HostMemoryReading machine, MemoryPolicy policy, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (Read(path) is not { } profile)
        {
            if (RecipeMemoryAdmission.HostBound(policy))
                throw new NotSupportedException("The MOSS-VL CPU loader cannot verify the requested RAM budget.");
            return null;
        }
        try
        {
            List<MemoryClaim> claims = RecipeMemoryAdmission.HostClaims(machine, policy, false, profile.Estimate, false);
            if (RecipeMemoryAdmission.HostBound(policy))
            {
                RecipeMemoryAdmission.ValidateClaims(claims);
                throw new NotSupportedException(profile.Explanation + " The requested RAM budget cannot be guaranteed.");
            }
            return MemoryReservation.Acquire(claims, cancel);
        }
        catch (OutOfHostMemoryException error) when (error.AvailableBytes.HasValue)
        {
            throw new OutOfHostMemoryException(Refusal(error.Message), error.RequiredBytes,
                error.TotalBytes, error.AvailableBytes.Value) { BlockedByReservation = error.BlockedByReservation };
        }
    }
}
