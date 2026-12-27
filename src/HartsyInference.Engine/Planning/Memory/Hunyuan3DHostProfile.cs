using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.Hunyuan3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Cold host weight storage for the Flux shape pipeline. A field-only admission
/// profile knows the file sizes but cannot price the decoder's private weight representation.</summary>
internal readonly record struct Hunyuan3DHostProfile(long MappedBytes, long OwnedBytes)
{
    internal Hunyuan3DConfig? Config { get; init; }
    internal bool FlashVdm { get; init; }
    internal bool FieldOnly { get; private init; }
    internal long PhysicalBytes => checked(MappedBytes + OwnedBytes);

    private HostMemoryEstimate WeightsEstimate => new()
    {
        OwnedBytes = OwnedBytes,
        StagedBytes = OwnedBytes,
        MappedBytes = MappedBytes,
        Declared = false,
        Parts = FieldOnly ? [new HostMemoryPart("shape checkpoint mappings", 0, MappedBytes)]
            : [new HostMemoryPart("Hunyuan3D shape F32 weights", OwnedBytes, 0, true),
                new HostMemoryPart("shape checkpoint mappings", 0, MappedBytes)],
    };

    internal MeshWorkspaceBudget? Workspace(int grid, bool cpu, int? chunk, bool cached)
    {
        if (Config is null) return null;
        Hunyuan3DWorkspace work = Hunyuan3DWorkspace.Estimate(Config, FlashVdm, grid, cpu, chunk, FieldOnly);
        return new MeshWorkspaceBudget(grid <= 0 ? Config.GridResolution : grid, grid <= 0, work.FieldAxis,
            work.DecodeBytes, work.SurfaceBytes, checked((cached ? 0 : OwnedBytes) + work.PeakBytes))
        {
            FieldOnly = FieldOnly,
        };
    }

    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy memory, VramTier tier, bool cached,
        MeshWorkspaceBudget? workspace = null)
    {
        if (FieldOnly) workspace ??= Workspace(0, false, null, cached);
        string resident = cached ? "already retains" : "load requires";
        string reason = FieldOnly
            ? "Hunyuan3D private weight costs are unknown. Only the scalar field minimum is checked."
            : $"Hunyuan3D {resident} {MemoryReservation.Size(OwnedBytes)} of private F32 weights "
                + $"and {MemoryReservation.Size(MappedBytes)} of file mappings.";
        if (workspace is not null)
        {
            string source = workspace.CheckpointDefault ? "checkpoint default" : "requested";
            reason += $" The {source} grid of {workspace.GridResolution} needs at least {MemoryReservation.Size(workspace.WorkspaceBytes)}"
                + $" more during {workspace.Phase}.";
        }
        reason += " Activation, mesh extraction and GPU peaks are unknown.";
        if ((!cached || workspace is not null) && machine.LoadRoom(memory.AllowsStorage) is null)
            reason += " Available RAM is unknown. Check host memory telemetry before loading.";
        if (RecipeMemoryAdmission.HostBound(memory)) reason += " The requested host memory policy cannot be guaranteed.";
        if (memory.VramLimitBytes.HasValue || memory.VramReserveBytes.HasValue)
            reason += " The requested device memory policy cannot be guaranteed.";
        MemoryFit fit = RecipeMemoryAdmission.PreviewHostLoad(machine, memory, tier, WeightsEstimate, reason, cached);
        if (workspace is null) return fit;
        HostMemoryFit host = fit.Host! with { Mesh = workspace };
        if (FieldOnly)
        {
            // The load snapshot supplies free readings and competing claims. Its zero known
            // conversion cost is not a measured weight size. Label the only known owned part.
            host = host with
            {
                Estimate = host.Estimate with
                {
                    OwnedBytes = workspace.WorkspaceBytes,
                    Parts = [.. host.Estimate.Parts, new HostMemoryPart("Hunyuan3D scalar field minimum", workspace.WorkspaceBytes, 0, true)],
                },
            };
        }
        if (fit.Verdict != MemoryFitVerdict.Infeasible)
        {
            try
            {
                RecipeMemoryAdmission.ValidateClaims(Claims(machine, memory, cached, workspace),
                    (host.Load!.PendingBytes, host.Load.PendingCommitBytes));
            }
            catch (OutOfHostMemoryException failure)
            {
                reason = WorkspaceReason(workspace, failure);
                host = host with
                {
                    Verdict = HostMemoryVerdict.Infeasible,
                    Reason = reason,
                    Load = host.Load! with { BlockedByReservation = failure.BlockedByReservation },
                };
                return fit with { Host = host, Verdict = MemoryFitVerdict.Infeasible, Reason = reason };
            }
            catch (NotSupportedException missing)
            {
                host = host with { Reason = missing.Message };
                return fit with { Host = host, Reason = missing.Message };
            }
        }
        return fit with { Host = host };
    }

    private List<MemoryClaim> Claims(HostMemoryReading machine, MemoryPolicy memory, bool cached, MeshWorkspaceBudget? workspace)
    {
        List<MemoryClaim> claims = RecipeMemoryAdmission.HostClaims(machine, memory, cached, WeightsEstimate, streamed: false);
        if (workspace is null) return claims;
        // A cap includes the retained weights on a hit. Current free readings already exclude them.
        long full = checked(OwnedBytes + workspace.WorkspaceBytes);
        if (memory.RamLimitBytes is long limit && full > limit)
            throw new OutOfHostMemoryException(MemoryReservation.LimitReason("Host RAM", full, limit, loadOnly: true), full, limit, limit);
        long? available = machine.LoadRoom(memory.AllowsStorage) is long free ? Math.Max(0, free - (memory.RamReserveBytes ?? 0)) : null;
        if (available is null && RecipeMemoryAdmission.HostBound(memory))
            throw new NotSupportedException("Available RAM is unknown. Cannot enforce the requested host budget.");
        return [new MemoryClaim("host", workspace.RequiredBytes, available),
            new MemoryClaim("commit", workspace.RequiredBytes, machine.AvailableCommitBytes)];
    }

    private string WorkspaceReason(MeshWorkspaceBudget workspace, Exception failure) =>
        $"The {workspace.Phase} minimum for grid {workspace.GridResolution} exceeds the budget. {failure.Message}"
        + (FieldOnly ? " Only the scalar field is included. Private weight costs are unknown." : "");

    /// <summary>Reserve the load plus its known generation window before conversion, then only the
    /// incremental window on a fresh reading after the weights are resident and the run gate is held.</summary>
    internal MemoryReservation? Reserve(HostMemoryReading machine, MemoryPolicy memory, CancellationToken cancel,
        bool cached = false, MeshWorkspaceBudget? workspace = null)
    {
        cancel.ThrowIfCancellationRequested();
        if (FieldOnly) workspace ??= Workspace(0, false, null, cached);
        try
        {
            List<MemoryClaim> claims = Claims(machine, memory, cached, workspace);
            if (RecipeMemoryAdmission.HostBound(memory))
            {
                RecipeMemoryAdmission.ValidateClaims(claims);
                throw new NotSupportedException("The full Hunyuan3D generation peak is unknown. The requested host memory policy cannot be guaranteed.");
            }
            if (memory.VramLimitBytes.HasValue || memory.VramReserveBytes.HasValue)
                throw new NotSupportedException("The Hunyuan3D GPU peak is unknown. The requested device memory policy cannot be guaranteed.");
            return claims.Count == 0 ? null : MemoryReservation.Acquire(claims, cancel);
        }
        catch (OutOfHostMemoryException failure) when (workspace is not null)
        {
            throw new OutOfHostMemoryException(WorkspaceReason(workspace, failure), failure.RequiredBytes,
                failure.TotalBytes, failure.AvailableBytes ?? 0) { BlockedByReservation = failure.BlockedByReservation };
        }
    }

    internal static Hunyuan3DHostProfile? Read(string path, string? flashVdmVaeDir)
        => Read(Hunyuan3DShapeFiles.Resolve(path, flashVdmVaeDir));

    internal static Hunyuan3DHostProfile? Read(Hunyuan3DShapeFiles files)
        => Read(files, allowFieldOnly: false);

    internal static Hunyuan3DHostProfile? ReadForAdmission(string path, string? flashVdmVaeDir)
        => ReadForAdmission(Hunyuan3DShapeFiles.Resolve(path, flashVdmVaeDir));

    internal static Hunyuan3DHostProfile? ReadForAdmission(Hunyuan3DShapeFiles files)
        => Read(files, allowFieldOnly: true);

    private static Hunyuan3DHostProfile? Read(Hunyuan3DShapeFiles files, bool allowFieldOnly)
    {
        Hunyuan3DConfig config;
        try
        {
            config = files.ReadConfig();
            // Only the plain 2.1 DiT selects a different weight representation on GPU.
            // Flux materializes the same F32 tensors before either backend takes ownership.
            if (config.PlainDit is not null && !allowFieldOnly) return null;
            Hunyuan3DConfig vae = files.ReadVaeConfig(config);
            if (vae.LatentTokens != config.LatentTokens) return null;
            config = vae;
        }
        catch (UnsupportedModelException) when (!allowFieldOnly)
        {
            return null;
        }

        SafeTensorHeader? replacement = files.VaeFile is null ? null : SafeTensorHeaderReader.Read(files.VaeFile);
        SafeTensorHeader[] shards = [.. files.Files.Select(static file => SafeTensorHeaderReader.Read(file))];
        Hunyuan3DHostProfile? weights = FromHeaders(config, shards, replacement);
        if (weights.HasValue || !allowFieldOnly || !Hunyuan3DWorkspace.ValidDimensions(config)) return weights;
        // A plain 2.1 denoiser or an additional tensor can defeat the exact weight inventory.
        // Both pipelines still allocate the same host scalar grid for the chosen decoder.
        return new Hunyuan3DHostProfile(checked(shards.Sum(s => s.FileLength) + (replacement?.FileLength ?? 0)), 0)
        {
            Config = config,
            FlashVdm = replacement is not null,
            FieldOnly = true,
        };
    }

    internal static Hunyuan3DHostProfile? FromHeaders(Hunyuan3DConfig config, IEnumerable<SafeTensorHeader> shards,
        SafeTensorHeader? replacement = null)
    {
        if (config.PlainDit is not null || config.CondDim != Dinov2Preset.Giant.HiddenSize) return null;
        // All shard mappings survive. LoadFromPath first merges original names (last shard wins),
        // then the converter strips component prefixes in the merged dictionary's iteration order.
        Dictionary<string, SafeTensorDescriptor> all = new(StringComparer.Ordinal);
        long mapped = 0;
        foreach (SafeTensorHeader shard in shards)
        {
            mapped = checked(mapped + shard.FileLength);
            foreach ((string key, SafeTensorDescriptor descriptor) in shard.Tensors)
            {
                // GetAllTensors must open even a shadowed descriptor before merging the shards.
                if (descriptor.DType.IsComplex || descriptor.DType.IsFnuz) return null;
                all[key] = descriptor;
            }
        }
        Weights dit = new(), dino = new(), vae = new();
        foreach ((string key, SafeTensorDescriptor descriptor) in all)
        {
            (string component, string name) = Hunyuan3DCheckpointConverter.Route(key);
            switch (component)
            {
                case "dino": dino.Tensors[name] = descriptor; break;
                case "dit": dit.Tensors[name] = descriptor; break;
                case "vae" when replacement is null: vae.Tensors[name] = descriptor; break;
                case "vae": break;
                default: return null;
            }
        }
        // FlashVDM keeps the bundled VAE's mapping but loads only the unprefixed external decoder.
        if (replacement is not null)
        {
            mapped = checked(mapped + replacement.FileLength);
            foreach ((string key, SafeTensorDescriptor descriptor) in replacement.Tensors)
                vae.Tensors.Add(key, descriptor);
        }
        if (!Dino(dino) || !Flux(dit, config) || !ShapeVae(vae, config)) return null;
        return new Hunyuan3DHostProfile(mapped, checked(dit.Owned + dino.Owned + vae.Owned))
        {
            Config = config,
            FlashVdm = replacement is not null,
        };
    }

    private sealed class Weights
    {
        public Dictionary<string, SafeTensorDescriptor> Tensors { get; } = new(StringComparer.Ordinal);
        public long Owned { get; private set; }

        public bool Take(string key, TensorShape shape, bool split = false)
        {
            if (!Tensors.Remove(key, out SafeTensorDescriptor? tensor) || tensor.Shape != shape
                || (split && shape.ElementCount > int.MaxValue)
                || (tensor.DType != DType.F32 && tensor.DType != DType.F16 && tensor.DType != DType.BF16))
                return false;
            // Only unsplit F32 weights borrow the original mapping. The VAE deinterleaves
            // directly into F32 destinations whose combined element count equals the source.
            if (split || tensor.DType != DType.F32)
                Owned = checked(Owned + shape.ElementCount * sizeof(float));
            return true;
        }

        public bool Linear(string key, int rows, int columns) =>
            Take(key + ".weight", new(rows, columns)) && Take(key + ".bias", new(rows));

        public bool Norm(string key, int width) =>
            Take(key + ".weight", new(width)) && Take(key + ".bias", new(width));
    }

    private static bool Dino(Weights w)
    {
        Dinov2Preset preset = Dinov2Preset.Giant;
        int h = preset.HiddenSize, f = preset.IntermediateSize;
        // Dinov2VisionEncoder never reads the pretraining mask token.
        w.Tensors.Remove("embeddings.mask_token");
        if (!w.Take("embeddings.cls_token", new(1, 1, h)) || !w.Take("embeddings.position_embeddings", new(1, preset.SequenceLength, h))
            || !w.Take("embeddings.patch_embeddings.projection.weight", new(h, 3, preset.PatchSize, preset.PatchSize))
            || !w.Take("embeddings.patch_embeddings.projection.bias", new(h)) || !w.Norm("layernorm", h)) return false;
        for (int i = 0; i < preset.NumLayers; i++)
        {
            string p = $"encoder.layer.{i}.";
            if (!w.Norm(p + "norm1", h) || !w.Norm(p + "norm2", h)
                || !w.Linear(p + "attention.attention.query", h, h) || !w.Linear(p + "attention.attention.key", h, h)
                || !w.Linear(p + "attention.attention.value", h, h) || !w.Linear(p + "attention.output.dense", h, h)
                || !w.Take(p + "layer_scale1.lambda1", new(h)) || !w.Take(p + "layer_scale2.lambda1", new(h))
                || !w.Linear(p + "mlp.weights_in", 2 * f, h) || !w.Linear(p + "mlp.weights_out", h, f)) return false;
        }
        return w.Tensors.Count == 0;
    }

    private static bool Flux(Weights w, Hunyuan3DConfig config)
    {
        int h = config.Width, f = config.MlpDim;
        if (h <= 0 || f <= 0 || config.NumHeads <= 0 || h % config.NumHeads != 0 || config.LatentChannels <= 0
            || config.DepthDouble <= 0 || config.DepthSingle <= 0) return false;
        int d = h / config.NumHeads;
        bool Embed(string name) => w.Linear(name + ".in_layer", h, config.TimestepEmbedDim) && w.Linear(name + ".out_layer", h, h);
        bool Norms(string name) => w.Take(name + ".query_norm.scale", new(d)) && w.Take(name + ".key_norm.scale", new(d));
        bool Stream(string p) => w.Linear(p + "mod.lin", checked(6 * h), h) && w.Linear(p + "attn.qkv", checked(3 * h), h)
            && w.Linear(p + "attn.proj", h, h) && Norms(p + "attn.norm")
            && w.Linear(p + "mlp.0", f, h) && w.Linear(p + "mlp.2", h, f);
        if (!w.Linear("latent_in", h, config.LatentChannels) || !w.Linear("cond_in", h, config.CondDim)
            || !Embed("time_in") || (config.GuidanceEmbed && !Embed("guidance_in"))
            || !w.Linear("final_layer.adaLN_modulation.1", checked(2 * h), h) || !w.Linear("final_layer.linear", config.LatentChannels, h))
            return false;
        for (int i = 0; i < config.DepthDouble; i++)
            if (!Stream($"double_blocks.{i}.img_") || !Stream($"double_blocks.{i}.txt_")) return false;
        for (int i = 0; i < config.DepthSingle; i++)
        {
            string p = $"single_blocks.{i}.";
            if (!w.Linear(p + "modulation.lin", checked(3 * h), h) || !w.Linear(p + "linear1", checked(3 * h + f), h)
                || !w.Linear(p + "linear2", h, checked(h + f)) || !Norms(p + "norm")) return false;
        }
        return w.Tensors.Count == 0;
    }

    private static bool ShapeVae(Weights w, Hunyuan3DConfig config)
    {
        int h = config.VaeWidth, heads = config.VaeNumHeads, down = config.GeoDownsample;
        if (h <= 0 || heads <= 0 || h % heads != 0 || down <= 0 || heads % down != 0 || config.FourierBands < 0
            || config.GeoMlpRatio <= 0 || config.VaeDepth <= 0 || !w.Linear("post_kl", h, config.LatentChannels)) return false;
        int d = h / heads;
        bool Norms(string p) => w.Norm(p + "attn.attention.q_norm", d) && w.Norm(p + "attn.attention.k_norm", d);
        bool Block(string p, int width, int ffn) => w.Norm(p + "ln_1", width) && w.Norm(p + "ln_2", width)
            && w.Linear(p + "attn.c_proj", width, width) && w.Linear(p + "mlp.c_fc", ffn, width) && w.Linear(p + "mlp.c_proj", width, ffn);
        for (int i = 0; i < config.VaeDepth; i++)
        {
            string p = $"transformer.resblocks.{i}.";
            if (!Block(p, h, checked(4 * h)) || !Norms(p)
                || !w.Take(p + "attn.c_qkv.weight", new(checked(3 * h), h), split: true)) return false;
        }
        int g = h / down;
        const string cross = "geo_decoder.cross_attn_decoder.";
        return (g == h || w.Linear("geo_decoder.latents_proj", g, h))
            && w.Linear("geo_decoder.query_proj", g, checked(3 + 6 * config.FourierBands))
            && Block(cross, g, checked(g * config.GeoMlpRatio)) && w.Norm(cross + "ln_3", g)
            && w.Take(cross + "attn.c_q.weight", new(g, g))
            && w.Take(cross + "attn.c_kv.weight", new(checked(2 * g), g), split: true)
            && (!config.GeoLnPost || (Norms(cross) && w.Norm("geo_decoder.ln_post", g)))
            && w.Linear("geo_decoder.output_proj", 1, g) && w.Tensors.Count == 0;
    }
}
