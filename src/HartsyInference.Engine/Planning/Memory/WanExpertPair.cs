using HartsyInference.Core.Backends;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Both Wan transformers outlive construction. SwapToExpert frees the old GPU weights before the next preload.
/// Keep this request-specific pair out of the primary checkpoint cache, since the caller can choose a different file.</summary>
internal sealed record WanExpertPair(string Path, string Stamp, HostMemoryPart High, HostMemoryPart Low, long DeviceBytes,
    long ConversionPeak, string? Missing)
{
    internal static WanExpertPair? Resolve(ModelSpec spec, IVideoRecipe recipe, VideoRequest? request)
    {
        if (recipe is not (WanVideoRecipe or BerniniRecipe) || string.IsNullOrWhiteSpace(request?.VideoSwapModel)) return null;
        string path = WanVideoRecipe.ResolveSwapPath(request.VideoSwapModel);
        FileInfo high = new(spec.LocalPath!);
        FileInfo low = new(path);
        string stamp = $"{high.Length}:{high.LastWriteTimeUtc.Ticks}:{low.Length}:{low.LastWriteTimeUtc.Ticks}";
        try
        {
            if (recipe is BerniniRecipe || request.Loras?.Entries.Count > 0)
                throw new NotSupportedException("Bernini conditioning and merged LoRAs need separate memory profiles.");
            Expert first = Read(high.FullName, "high-noise expert");
            Expert second = Read(low.FullName, "low-noise expert");
            if (first.Shapes.Count != second.Shapes.Count || first.Shapes.Any(entry =>
                !second.Shapes.TryGetValue(entry.Key, out TensorShape shape) || !shape.Equals(entry.Value)))
                throw new NotSupportedException("The two Wan experts have different tensor layouts.");

            // Reshape2d has a temporary F32 copy of the patch before LoadF32 prepares the norms.
            // The second load keeps the first expert's prepared weights alive.
            long conversion = Math.Max(first.ConversionPeak, checked(first.Host.OwnedBytes + second.ConversionPeak));
            return new(path, stamp, first.Host, second.Host, Math.Max(first.DeviceBytes, second.DeviceBytes), conversion, null);
        }
        catch (Exception unsupported) when (unsupported is not (OperationCanceledException or OutOfMemoryException))
        {
            return new(path, stamp, default, default, 0, 0,
                $"Cannot bound the Wan high-noise and low-noise expert pair. {unsupported.Message}");
        }
    }

    /// <summary>Preview and construction both resolve the catalog entry, including when the caller supplies no swap.</summary>
    internal static MemoryEstimateRequest Preview(ModelSpec spec, IVideoRecipe recipe, MemoryEstimateRequest work)
    {
        VideoRequest? request = InferenceEngine.WithCatalogSwapExpert(spec,
            new VideoRequest { Prompt = string.Empty, VideoSwapModel = work.VideoSwapModel });
        return work with { VideoSwapModel = request?.VideoSwapModel, WanExperts = Resolve(spec, recipe, request) };
    }

    /// <summary>A placement preference alone still allows the original swap executor to run unprofiled.</summary>
    internal static bool RequiresBound(MemoryPolicy memory) => memory.RamLimitBytes is not null || memory.VramLimitBytes is not null
        || memory.PinnedRamLimitBytes is not null || memory.RamReserveBytes is > 0 || memory.VramReserveBytes is > 0 || !memory.AllowsStorage;

    /// <summary>Hard limits cannot be certified by the single-expert fallback.</summary>
    internal string? Unavailable(CheckpointMemoryProfile profile, bool cpu, PlacementConfig placement)
    {
        if (Missing is not null) return Missing;
        static bool OnCpu(string? selector) => !string.IsNullOrWhiteSpace(selector) && BackendFactory.CanonicalDeviceKey(selector) == "cpu";
        if (cpu || OnCpu(placement.TextEncoderDevice) || OnCpu(placement.VaeDevice))
            return "Wan dual-expert CPU workspace is unprofiled.";
        return profile.HasWanSideModels ? null : "Wan dual-expert admission needs local umT5 and VAE headers.";
    }

    private sealed record Expert(HostMemoryPart Host, long DeviceBytes, long ConversionPeak, Dictionary<string, TensorShape> Shapes);

    private static Expert Read(string path, string name)
    {
        if (CheckpointSource.Sniff(path) != ModelFormat.SafeTensors)
            throw new NotSupportedException("The paired profile supports floating-point safetensors.");
        IReadOnlyDictionary<string, SafeTensorDescriptor> tensors = SafeTensorHeaderReader.Read(path).Tensors;
        bool original = WanVideoCheckpointConverter.IsOriginalNaming(tensors.Keys);
        Dictionary<string, TensorShape> shapes = new(StringComparer.Ordinal);
        long mapped = 0, owned = 0, device = 0, patchPeak = 0, transient = 0;
        foreach ((string raw, SafeTensorDescriptor item) in tensors)
        {
            string? key = WanVideoCheckpointConverter.MapKey(raw, original);
            DType type = item.DType;
            if (key is null || type != DType.F32 && type != DType.F16 && type != DType.BF16
                || key.Contains("image_embedder.", StringComparison.Ordinal) || key.Contains(".add_k_proj.", StringComparison.Ordinal)
                || !shapes.TryAdd(key, item.Shape))
                throw new NotSupportedException($"Unsupported expert tensor '{raw}' ({type}).");

            checked
            {
                long f32 = item.Shape.ElementCount * sizeof(float);
                mapped += item.ByteLength;
                bool patch = key == "patch_embedding.weight";
                bool widen = type != DType.F32 && (key.EndsWith("scale_shift_table", StringComparison.Ordinal)
                    || key.EndsWith(".norm_q.weight", StringComparison.Ordinal) || key.EndsWith(".norm_k.weight", StringComparison.Ordinal)
                    || key.EndsWith(".norm2.weight", StringComparison.Ordinal) || key.EndsWith(".norm2.bias", StringComparison.Ordinal));
                if (patch) patchPeak = type == DType.F32 ? f32 : 2 * f32;
                if (patch || widen) owned += f32;
                device += patch || widen ? f32 : item.ByteLength;
                // Dual-expert branches use F32 activations. CUDA high-precision BF16 GEMM widens one matrix at a time.
                if (type == DType.BF16 && item.Shape.Rank == 2) transient = Math.Max(transient, f32);
            }
        }
        if (!shapes.TryGetValue("patch_embedding.weight", out TensorShape patchShape) || patchShape.Rank != 5
            || !shapes.ContainsKey("proj_out.weight") || !shapes.ContainsKey("blocks.0.ffn.net.0.proj.weight"))
            throw new NotSupportedException("Expected plain Wan patch embedding, output head and transformer blocks.");
        return new Expert(new HostMemoryPart(name, owned, mapped, Firm: true), checked(device + transient),
            Math.Max(owned, patchPeak), shapes);
    }
}
