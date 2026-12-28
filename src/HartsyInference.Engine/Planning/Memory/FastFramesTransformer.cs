using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Host copies made by WanVideoTransformer.LoadWeights after preparing the generator.
/// Both byte counts are additional to the generator. The text encoder and the frame caches load separately.</summary>
internal sealed record FastFramesTransformer(long Retained, long Peak)
{
    internal int Width { get; init; }
    internal int Layers { get; init; }

    internal static FastFramesTransformer Read(IReadOnlyList<PytorchTensorDescriptor> descriptors, bool cpu) =>
        Project(ConvertedShapes(descriptors.Select(t => (t.Name, t.Shape, t.DType)), FastFramesRecipe.GeneratorKeyPrefix), cpu);

    /// <summary>CastCopies widens every half tensor before Wan conversion. F32 inputs remain borrowed.</summary>
    internal static (FastFramesTransformer Transformer, long Copies) ReadCpu(SafeTensorHeader header)
    {
        Dictionary<string, TensorShape> shapes = ConvertedShapes(header.Tensors.Values.Select(t => (t.Name, t.Shape, t.DType)), "");
        long copies = 0;
        foreach (SafeTensorDescriptor tensor in header.Tensors.Values)
        {
            if (tensor.ByteLength != Tensor.ComputeByteSize(tensor.Shape, tensor.DType))
                throw new InvalidDataException($"Invalid FastFrames tensor length for '{tensor.Name}'.");
            if (tensor.DType != DType.F32)
                copies = checked(copies + Tensor.ComputeByteSize(tensor.Shape, DType.F32));
        }
        return (Project(shapes, cpu: true), copies);
    }

    private static FastFramesTransformer Project(Dictionary<string, TensorShape> shapes, bool cpu)
    {
        if (!shapes.TryGetValue("patch_embedding.weight", out TensorShape patch) || patch.Rank != 5)
            throw new InvalidDataException("FastFrames needs a rank-five patch_embedding.weight.");
        int width = checked((int)patch[0]);
        int channels = FastFramesRecipe.ConfigFor(width).LatentChannels;
        if (patch != new TensorShape([width, channels, 1, 2, 2])
            || !shapes.TryGetValue("proj_out.weight", out TensorShape head) || head != new TensorShape(4 * channels, width))
            throw new NotSupportedException("The FastFrames memory profile requires the Wan text-to-video patch and output head.");

        // Reshape2d always copies to a new F32 matrix. Its intermediate cast is freed before the first LoadF32.
        // Both CPU readers supply F32. The archive GPU reader supplies F16.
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

    private static Dictionary<string, TensorShape> ConvertedShapes(
        IEnumerable<(string Name, TensorShape Shape, DType DType)> descriptors, string prefix)
    {
        // Only the archive reader strips the envelope and wrapper before Wan conversion.
        Dictionary<string, TensorShape> source = new(StringComparer.Ordinal);
        foreach ((string name, TensorShape shape, DType dtype) in descriptors)
        {
            if (!name.StartsWith(prefix, StringComparison.Ordinal))
                throw new InvalidDataException($"Unexpected FastFrames generator key '{name}'.");
            if (dtype != DType.F32 && dtype != DType.F16 && dtype != DType.BF16)
                throw new NotSupportedException($"Unsupported FastFrames generator precision for '{name}'.");
            if (!source.TryAdd(name[prefix.Length..], shape))
                throw new NotSupportedException($"Duplicate FastFrames generator tensor '{name}'.");
        }
        if (PixVidKeyNames.Matches(source.Keys))
            throw new NotSupportedException("FastFrames does not use the PixVid pixel head.");
        bool original = WanVideoCheckpointConverter.IsOriginalNaming(source.Keys);
        Dictionary<string, TensorShape> shapes = new(StringComparer.Ordinal);
        foreach ((string name, TensorShape shape) in source)
        {
            string? key = WanVideoCheckpointConverter.MapKey(name, original);
            if (key is null || key.Contains("image_embedder.", StringComparison.Ordinal)
                || key.Contains(".add_k_proj.", StringComparison.Ordinal)
                || key.EndsWith(".weight_scale", StringComparison.Ordinal)
                || key.EndsWith(".scale_weight", StringComparison.Ordinal)
                || key.EndsWith(".comfy_quant", StringComparison.Ordinal)
                || !shapes.TryAdd(key, shape))
                throw new NotSupportedException($"Unsupported or duplicate FastFrames generator tensor '{name}'.");
        }
        return shapes;
    }
}
