using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>Where a Depth Anything 3 checkpoint keeps its tensors: the official safetensors (<c>model.backbone.pretrained.*</c>, torch.hub DINOv2 names with a fused
/// <c>attn.qkv</c>) or the Comfy-Org repack (<c>model.backbone.embeddings.*</c> and <c>encoder.layer.N.*</c>, Hugging Face DINOv2 names with split projections). The heads
/// and the camera decoder are named alike in both. <see cref="Root"/> is <c>model.</c> or empty.</summary>
internal sealed record Da3Layout(string Root, bool Official)
{
    /// <summary>Finds the layout of <paramref name="weights"/>.</summary>
    /// <exception cref="NotSupportedException">No Depth Anything 3 backbone is in the file.</exception>
    public static Da3Layout Detect(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        foreach (string root in new[] { "model.", "" })
        {
            if (weights.ContainsKey(root + "backbone.pretrained.cls_token")) return new Da3Layout(root, true);
            if (weights.ContainsKey(root + "backbone.embeddings.cls_token")) return new Da3Layout(root, false);
        }
        throw new NotSupportedException("Not a Depth Anything 3 checkpoint: no 'backbone.pretrained.cls_token' or 'backbone.embeddings.cls_token' tensor.");
    }

    /// <summary>Prefix of the backbone's own tensors (before <c>cls_token</c>, <c>blocks.N</c> or <c>encoder.layer.N</c>).</summary>
    public string BackbonePrefix => Official ? Root + "backbone.pretrained." : Root + "backbone.";

    public string ClsTokenName => Official ? "cls_token" : "embeddings.cls_token";

    public string CameraTokenName => Official ? "camera_token" : "embeddings.camera_token";

    public string BackboneKey(string name) => BackbonePrefix + name;

    private string Block(int index, string name) => Official ? $"blocks.{index}.{name}" : $"encoder.layer.{index}.{name}";

    /// <summary>The number of transformer blocks the file has.</summary>
    public int CountBlocks(IReadOnlyDictionary<string, Tensor> weights)
    {
        int blocks = 0;
        while (weights.ContainsKey(BackboneKey(Block(blocks, "norm1.weight")))) blocks++;
        return blocks;
    }

    /// <summary>The first block with a Q/K LayerNorm (where alternating attention, RoPE and the norm start), or -1 when none has.</summary>
    public int FirstQkNormBlock(IReadOnlyDictionary<string, Tensor> weights, int blocks)
    {
        for (int i = 0; i < blocks; i++)
            if (weights.ContainsKey(BackboneKey(Block(i, Official ? "attn.q_norm.weight" : "attention.q_norm.weight")))) return i;
        return -1;
    }

    /// <summary>The backbone's tensors by the Hugging Face DINOv2 names <see cref="Dinov2VisionEncoder"/> reads, with Q and K (their rows, biases and norms) permuted
    /// per head for the blocks that rotate them, so the rotation is the engine's rotate-half (<see cref="Da3RopeTables"/>). Nothing else is copied; the permuted copies join
    /// <paramref name="owned"/>, which the caller disposes.</summary>
    public Dictionary<string, Tensor> BackboneWeights(IReadOnlyDictionary<string, Tensor> weights, Da3Preset preset, ICollection<Tensor> owned)
    {
        Dictionary<string, Tensor> backbone;
        if (Official)
        {
            backbone = Dinov2HubKeys.Remap(weights, BackbonePrefix, preset.Backbone);
        }
        else
        {
            backbone = new Dictionary<string, Tensor>(StringComparer.Ordinal);
            foreach ((string key, Tensor tensor) in weights)
                if (key.StartsWith(BackbonePrefix, StringComparison.Ordinal)) backbone[key[BackbonePrefix.Length..]] = tensor;
        }

        int headDim = preset.Backbone.HiddenSize / preset.Backbone.NumHeads;
        int[] order = Da3RopeTables.ChannelOrder(headDim);
        // A single-view model (AltStart -1) has no Q/K norm and no RoPE: nothing to permute.
        for (int i = preset.IsSingleView ? preset.Backbone.NumLayers : preset.AltStart; i < preset.Backbone.NumLayers; i++)
        {
            string layer = $"encoder.layer.{i}.attention.";
            foreach (string part in new[] { "attention.query", "attention.key" })
            {
                backbone[layer + part + ".weight"] = Own(PermuteHeads(backbone[layer + part + ".weight"], headDim, order), owned);
                backbone[layer + part + ".bias"] = Own(PermuteHeads(backbone[layer + part + ".bias"], headDim, order), owned);
            }
            foreach (string norm in new[] { "q_norm", "k_norm" })
            {
                backbone[layer + norm + ".weight"] = Own(PermuteHeads(backbone[layer + norm + ".weight"], headDim, order), owned);
                backbone[layer + norm + ".bias"] = Own(PermuteHeads(backbone[layer + norm + ".bias"], headDim, order), owned);
            }
        }
        return backbone;
    }

    private static Tensor Own(Tensor tensor, ICollection<Tensor> owned)
    {
        owned.Add(tensor);
        return tensor;
    }

    /// <summary>A copy of <paramref name="source"/> (<c>[heads·headDim, ...]</c> rows, or a <c>[headDim]</c> norm) whose rows are reordered within each head:
    /// new row <c>j</c> is old row <c>order[j]</c>.</summary>
    internal static unsafe Tensor PermuteHeads(Tensor source, int headDim, int[] order)
    {
        Tensor f32 = Dinov2VisionEncoder.F32(source);   // a widened copy for a 16-bit source, disposed below
        long rows = f32.Shape[0], rowWidth = f32.ElementCount / rows;
        if (rows % headDim != 0)
            throw new InvalidDataException($"A {f32.Shape} tensor does not split into heads of {headDim} rows.");
        Tensor result = new(f32.Shape, DType.F32);
        float* src = (float*)f32.DataPointer, dst = (float*)result.DataPointer;
        for (long head = 0; head < rows / headDim; head++)
        {
            for (int j = 0; j < headDim; j++)
            {
                float* from = src + (head * headDim + order[j]) * rowWidth;
                float* to = dst + (head * headDim + j) * rowWidth;
                for (long c = 0; c < rowWidth; c++) to[c] = from[c];
            }
        }
        if (!ReferenceEquals(f32, source)) f32.Dispose();
        return result;
    }
}
