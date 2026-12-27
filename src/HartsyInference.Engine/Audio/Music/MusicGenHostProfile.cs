using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Codecs;
using HartsyInference.Audio.Models.Codecs.EnCodec;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio;

/// <summary>Private EnCodec weights and one shared mapping for a combined F32 MusicGen Small checkpoint.</summary>
internal sealed record MusicGenHostProfile(long MappedBytes, long FusedBytes, IReadOnlyList<string> Fusions)
{
    internal const string Small = "facebook/musicgen-small";

    /// <summary>Read only a local checkpoint the combined loader prefers. Do not probe the hub or create stand-ins.</summary>
    internal static MusicGenHostProfile? ReadLocal()
    {
        string path = Path.Combine(AudioModelCache.RepoDirectoryPath(Small, "music"), "model.safetensors");
        if (!File.Exists(path)) return null;
        return Read(SafeTensorHeaderReader.Read(path).Tensors, static t => (t.DType, t.Shape));
    }

    /// <summary>Use identical routing for a preview header and the actual mapping held by the runner.</summary>
    internal static MusicGenHostProfile? Read<T>(IReadOnlyDictionary<string, T> raw, Func<T, (DType Type, TensorShape Shape)> describe)
    {
        const string codecPrefix = "audio_encoder.";
        if (raw.ContainsKey("emb.0.weight") || raw.ContainsKey("transformer.layers.0.self_attn.in_proj_weight")
            || !raw.ContainsKey("decoder.model.decoder.layers.23.self_attn.q_proj.weight")
            || !raw.ContainsKey("text_encoder.encoder.final_layer_norm.weight")
            || !raw.TryGetValue("decoder.model.decoder.layer_norm.weight", out T? norm)
            || describe(norm).Shape != new TensorShape(MusicGenConfig.Small.Hidden)) return null;

        long mapped = 0;
        Dictionary<string, TensorShape> codec = new(StringComparer.Ordinal);
        foreach ((string name, T value) in raw)
        {
            (DType type, TensorShape shape) = describe(value);
            if (type != DType.F32) return null;
            mapped = checked(mapped + Tensor.ComputeByteSize(shape, type));
            if (name.StartsWith(codecPrefix, StringComparison.Ordinal))
                codec.Add(name[codecPrefix.Length..], shape);
        }
        Dictionary<string, TensorShape> weights = MusicGenCheckpointConverter.ConvertEnCodec(codec);
        List<string> fusions = [];
        long owned = 0;
        foreach (string prefix in ConvPrefixes())
        {
            if (!weights.TryGetValue(prefix + ".weight_g", out TensorShape g)
                || !weights.TryGetValue(prefix + ".weight_v", out TensorShape v))
            {
                if (!weights.ContainsKey(prefix + ".weight")) return null;
                continue;
            }
            if (v.Rank != 3 || g.ElementCount != v[0]) return null;
            owned = checked(owned + Tensor.ComputeByteSize(v, DType.F32));
            fusions.Add(prefix);
        }
        return new MusicGenHostProfile(mapped, owned, fusions);
    }

    // Both 32 kHz SEANet stacks have a stem, four stages with one residual block each and a final projection.
    private static IEnumerable<string> ConvPrefixes()
    {
        yield return "encoder.model.0.conv.conv";
        yield return "decoder.model.0.conv.conv";
        for (int i = 0; i < EnCodecConfig.EnCodec32kHz.Ratios.Count; i++)
        {
            int index = 3 + 3 * i;
            yield return $"encoder.model.{index}.conv.conv";
            yield return $"decoder.model.{index}.convtr.convtr";
            foreach (int layer in new[] { 1, 3 })
            {
                yield return $"encoder.model.{index - 2}.block.{layer}.conv.conv";
                yield return $"decoder.model.{index + 1}.block.{layer}.conv.conv";
            }
        }
        yield return "encoder.model.15.conv.conv";
        yield return "decoder.model.15.conv.conv";
    }

    /// <summary>Compose the same normalized weights SEANet would create and give the runner ownership of the copies.</summary>
    internal void PrepareCodec(Dictionary<string, Tensor> weights, LoadScope owner)
    {
        foreach (string prefix in Fusions)
        {
            Tensor g = weights[prefix + ".weight_g"], v = weights[prefix + ".weight_v"];
            Tensor fused = prefix.EndsWith(".convtr.convtr", StringComparison.Ordinal)
                ? WeightNormFusionT.Fuse(g, v) : WeightNormFusion.Fuse(g, v);
            weights[prefix + ".weight"] = owner.Add(fused);
            weights.Remove(prefix + ".weight_g");
            weights.Remove(prefix + ".weight_v");
        }
    }

    /// <summary>Budget the decoder's full self-attention KV cache on every request, regardless of cache hits.</summary>
    internal (int Batch, int Capacity, PartialHostAdmission Admission) Plan(MusicRequest request)
    {
        MusicGenConfig config = MusicGenConfig.Small;
        (_, int capacity, int batch) = MusicGenPipeline.Geometry(config, MusicCatalog.Seconds(request, audioGen: false),
            MusicCatalog.Guidance(request) ?? config.GuidanceScale);
        long workspace = checked(2L * sizeof(float) * config.NumLayers * config.NumHeads * config.HeadDim * batch * capacity);
        HostMemoryEstimate weights = new()
        {
            MappedBytes = MappedBytes, OwnedBytes = FusedBytes, StagedBytes = FusedBytes, Declared = false,
            Parts = [new HostMemoryPart("MusicGen combined checkpoint", FusedBytes, MappedBytes, Firm: true)],
        };
        return (batch, capacity, new PartialHostAdmission("MusicGen", weights, workspace, "MusicGen decoder KV cache", false));
    }

    internal MemoryFit Preview(MusicRequest request, HostMemoryReading machine, MemoryPolicy memory, VramTier tier, bool cached, bool assumed)
    {
        (int batch, int capacity, PartialHostAdmission admission) = Plan(request);
        const string reason = "CPU MusicGen minimum includes EnCodec weight fusion and decoder self-attention KV. "
            + "Text encoding, cross-attention and audio decoding peaks are unknown.";
        MemoryFit fit = admission.Preview(machine, memory, tier, cached, reason);
        HostMemoryFit host = fit.Host!;
        long required = checked(host.Load!.RequiredBytes + admission.WorkspaceBytes);
        MusicWorkspaceBudget music = new(batch, capacity, admission.WorkspaceBytes, required, admission.Phase!)
        {
            Cached = cached, AssumedDefaults = assumed,
        };
        return fit with
        {
            Host = host with { Music = music },
            Estimate = new MemoryEstimate
            {
                FamilyId = "musicgen", Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                Phases = [new MemoryPhase(MemoryComponent.Stage, checked(MappedBytes + FusedBytes), admission.WorkspaceBytes, FusedBytes, true)],
            },
        };
    }
}
