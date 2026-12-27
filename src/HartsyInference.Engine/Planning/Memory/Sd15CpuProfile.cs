using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The SD1.5 CPU loader's mandatory allocations, before any request-dependent kernel runs.</summary>
internal sealed class Sd15CpuProfile
{
    private const string ClipPrefix = "cond_stage_model.transformer.";
    private static readonly HashSet<string> ClipWeights = ClipNames();

    private Sd15CpuProfile(long clipBytes, long mappedBytes)
    {
        Estimate = new HostMemoryEstimate
        {
            Declared = false,
            OwnedBytes = clipBytes,
            StagedBytes = clipBytes,
            MappedBytes = mappedBytes,
            Parts = [new HostMemoryPart("CLIP-L F32 copies", clipBytes, 0, true), new HostMemoryPart("checkpoint", 0, mappedBytes)],
        };
    }

    /// <summary>The full mapping survives until Sd15RecipePipeline.Dispose. Only widened CLIP weights own storage at load.</summary>
    internal HostMemoryEstimate Estimate { get; }

    /// <summary>Read only single-file LDM checkpoints with ordinary floating-point weights.</summary>
    internal static Sd15CpuProfile? Read(CheckpointHeader header, long mappedBytes)
    {
        if (header.Format != ModelFormat.SafeTensors || !header.Descriptors.ContainsKey("model.diffusion_model.input_blocks.0.0.weight")
            || !header.Descriptors.ContainsKey(ClipPrefix + "text_model.embeddings.token_embedding.weight")
            || !header.Descriptors.ContainsKey("first_stage_model.decoder.conv_in.weight"))
            return null;
        long clipBytes = 0;
        foreach (SafeTensorDescriptor tensor in header.Descriptors.Values)
        {
            if (tensor.Name == ClipPrefix + "text_model.embeddings.position_ids" || tensor.DType == DType.F32) continue;
            if (tensor.DType != DType.F16 && tensor.DType != DType.BF16) return null;
            if (ClipWeights.Contains(tensor.Name))
                clipBytes = checked(clipBytes + DType.F32.ComputeByteCount(tensor.Shape.ElementCount));
        }
        return new Sd15CpuProfile(clipBytes, mappedBytes);
    }

    /// <summary>Fitting the minimum cannot establish a fit for generation.</summary>
    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy memory, VramTier tier)
    {
        string reason = UnknownReason(memory);
        bool refused = false;
        try
        {
            RecipeMemoryAdmission.ValidateClaims(RecipeMemoryAdmission.HostClaims(machine, memory, false, Estimate, false));
        }
        catch (Exception failure) when (failure is OutOfHostMemoryException or NotSupportedException)
        {
            reason = failure.Message;
            refused = failure is OutOfHostMemoryException;
        }
        return new MemoryFit
        {
            Verdict = refused ? MemoryFitVerdict.Infeasible : MemoryFitVerdict.Unknown,
            EffectiveTier = tier,
            Reason = reason,
            Host = new HostMemoryFit
            {
                Verdict = refused ? HostMemoryVerdict.Infeasible : HostMemoryVerdict.Unknown,
                Estimate = Estimate,
                TotalBytes = machine.TotalBytes,
                Reason = reason,
            },
        };
    }

    /// <summary>Reserve only cold load copies. A hard budget also requires bounds on the generation work.</summary>
    internal MemoryReservation? Admit(HostMemoryReading machine, MemoryPolicy memory, bool cached, CancellationToken cancel)
    {
        List<MemoryClaim> claims = RecipeMemoryAdmission.HostClaims(machine, memory, cached, Estimate, false);
        if (RecipeMemoryAdmission.HostBound(memory))
        {
            RecipeMemoryAdmission.ValidateClaims(claims);
            throw new NotSupportedException(UnknownReason(memory));
        }
        return claims.Count == 0 ? null : MemoryReservation.Acquire(claims, cancel);
    }

    private string UnknownReason(MemoryPolicy memory) =>
        $"SD1.5 CPU load needs {MemoryReservation.Size(Estimate.OwnedBytes)} for CLIP-L copies and retains a "
        + $"{MemoryReservation.Size(Estimate.MappedBytes)} file mapping. CPU kernel copies and generation workspace "
        + "are unprofiled, so the full RAM peak is unknown."
        + (RecipeMemoryAdmission.HostBound(memory) ? " The requested host memory policy cannot be guaranteed." : "");

    private static HashSet<string> ClipNames()
    {
        // ClipTextEncoder.LoadWeights widens exactly these weights, ignoring position IDs and extra checkpoint keys.
        const string Text = ClipPrefix + "text_model.";
        HashSet<string> names = new(StringComparer.Ordinal)
        {
            Text + "embeddings.token_embedding.weight", Text + "embeddings.position_embedding.weight",
            Text + "final_layer_norm.weight", Text + "final_layer_norm.bias", ClipPrefix + "text_projection.weight",
        };
        string[] modules = ["layer_norm1", "layer_norm2", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.out_proj", "mlp.fc1", "mlp.fc2"];
        int layers = ClipTextEncoderConfig.Sd15.NumLayers;
        for (int i = 0; i < layers; i++)
        {
            foreach (string module in modules)
            {
                names.Add($"{Text}encoder.layers.{i}.{module}.weight");
                names.Add($"{Text}encoder.layers.{i}.{module}.bias");
            }
        }
        return names;
    }
}
