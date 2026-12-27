using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Host copies made by WanVideoTransformer.LoadWeights after the entire EMA generator is resident.
/// Both byte counts are additional to the generator. The text encoder and the frame caches load separately.</summary>
internal sealed record FastFramesTransformer(long Retained, long Peak)
{
    internal int Width { get; init; }
    internal int Layers { get; init; }

    internal static FastFramesTransformer Read(IReadOnlyList<PytorchTensorDescriptor> descriptors, bool cpu)
    {
        Dictionary<string, TensorShape> shapes = ConvertedShapes(descriptors);
        if (!shapes.TryGetValue("patch_embedding.weight", out TensorShape patch) || patch.Rank != 5)
            throw new InvalidDataException("FastFrames needs a rank-five patch_embedding.weight.");
        int width = checked((int)patch[0]);
        int channels = FastFramesRecipe.ConfigFor(width).LatentChannels;
        if (patch != new TensorShape([width, channels, 1, 2, 2])
            || !shapes.TryGetValue("proj_out.weight", out TensorShape head) || head != new TensorShape(4 * channels, width))
            throw new NotSupportedException("The FastFrames memory profile requires the Wan text-to-video patch and output head.");

        // Reshape2d always copies to a new F32 matrix. Its intermediate cast is freed before the first LoadF32.
        // All tensors have the archive reader's target dtype by now, irrespective of their source precision.
        bool widen = FastFramesRecipe.GeneratorType(cpu) != DType.F32;
        long retained = checked(patch.ElementCount * sizeof(float));
        long patchPeak = widen ? checked(2 * retained) : retained;
        Add("scale_shift_table", 2L * width);
        int layers = shapes.Keys.Count(static key => key.StartsWith("blocks.", StringComparison.Ordinal)
            && key.EndsWith(".ffn.net.0.proj.weight", StringComparison.Ordinal));
        if (layers == 0)
            throw new InvalidDataException("FastFrames needs at least one Wan transformer block.");
        for (int layer = 0; layer < layers; layer++)
        {
            string prefix = $"blocks.{layer}.";
            if (!shapes.ContainsKey(prefix + "ffn.net.0.proj.weight"))
                throw new InvalidDataException($"FastFrames is missing the feed-forward projection for block {layer}.");
            Add(prefix + "scale_shift_table", 6L * width);
            Add(prefix + "attn1.norm_q.weight", width);
            Add(prefix + "attn1.norm_k.weight", width);
            Add(prefix + "attn2.norm_q.weight", width);
            Add(prefix + "attn2.norm_k.weight", width);
            Add(prefix + "norm2.weight", width);
            if (shapes.ContainsKey(prefix + "norm2.bias")) Add(prefix + "norm2.bias", width);
        }
        return new(retained, Math.Max(retained, patchPeak)) { Width = width, Layers = layers };

        void Add(string key, long elements)
        {
            if (!shapes.TryGetValue(key, out TensorShape shape) || shape.ElementCount != elements)
                throw new InvalidDataException($"Missing or inconsistent FastFrames tensor '{key}'.");
            if (widen) retained = checked(retained + elements * sizeof(float));
        }
    }

    private static Dictionary<string, TensorShape> ConvertedShapes(IReadOnlyList<PytorchTensorDescriptor> descriptors)
    {
        // Inspect returns archive names. Read strips the envelope and wrapper before the converter decides
        // whether to rename original Wan keys (including the norm3 -> norm2 swap) in insertion order.
        const string prefix = FastFramesRecipe.GeneratorKeyPrefix;
        string[] names = new string[descriptors.Count];
        for (int i = 0; i < descriptors.Count; i++)
        {
            PytorchTensorDescriptor tensor = descriptors[i];
            if (!tensor.Name.StartsWith(prefix, StringComparison.Ordinal))
                throw new InvalidDataException($"Unexpected FastFrames generator key '{tensor.Name}'.");
            if (tensor.DType != DType.F32 && tensor.DType != DType.F16 && tensor.DType != DType.BF16)
                throw new NotSupportedException($"Unsupported FastFrames generator precision for '{tensor.Name}'.");
            names[i] = tensor.Name[prefix.Length..];
        }
        if (PixVidKeyNames.Matches(names))
            throw new NotSupportedException("FastFrames does not use the PixVid pixel head.");
        bool original = WanVideoCheckpointConverter.IsOriginalNaming(names);
        Dictionary<string, TensorShape> shapes = new(StringComparer.Ordinal);
        for (int i = 0; i < names.Length; i++)
        {
            string? key = WanVideoCheckpointConverter.MapKey(names[i], original);
            if (key is null || key.Contains("image_embedder.", StringComparison.Ordinal)
                || key.Contains(".add_k_proj.", StringComparison.Ordinal)
                || key.EndsWith(".weight_scale", StringComparison.Ordinal)
                || key.EndsWith(".scale_weight", StringComparison.Ordinal)
                || key.EndsWith(".comfy_quant", StringComparison.Ordinal)
                || !shapes.TryAdd(key, descriptors[i].Shape))
                throw new NotSupportedException($"Unsupported or duplicate FastFrames generator tensor '{names[i]}'.");
        }
        return shapes;
    }
}
