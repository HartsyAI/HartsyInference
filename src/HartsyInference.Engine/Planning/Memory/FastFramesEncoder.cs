using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Mandatory host storage in VideoRecipeUtils.LoadUmt5. Peak excludes the live file mapping.
/// PromptBytes is the additional cache populated by the first padded prompt, independent of backend.</summary>
internal sealed record FastFramesEncoder(long Mapped, long Retained, long Peak, long PromptBytes, long CpuProjectionBytes = 0)
{
    /// <summary>Byte count used by PixVid's MakeRoom call over the prepared encoder weights.
    /// F32 tables and norms, packed projection matrices, no scale metadata or tokenizer.</summary>
    internal long PreloadBytes { get; private init; }

    internal long ThroughPrompt(bool cpu) => checked(Retained + PromptBytes + (cpu ? CpuProjectionBytes : 0));

    internal static long MissingPromptBytes(T5TextEncoder encoder) => encoder.MissingPositionBiasBytes(WanVideoRecipe.TokenLength);

    /// <summary>CpuBackend.Linear widens one projection per call even when every positional bias is cached.</summary>
    internal static long PromptClaim(T5TextEncoder encoder, bool cpu)
    {
        long cast = 0;
        if (cpu)
        {
            foreach (Tensor weight in encoder.EnumerateWeights())
                if (weight.DType != DType.F32) cast = Math.Max(cast, checked(weight.ElementCount * sizeof(float)));
        }
        return checked(MissingPromptBytes(encoder) + cast);
    }

    internal static FastFramesEncoder? ReadLocal()
    {
        try
        {
            string path = ModelDownloader.TargetPath(SideModels.Umt5Xxl);
            if (!File.Exists(path)) return null;
            return Read(path);
        }
        catch (Exception error) when (error is not (OperationCanceledException or OutOfMemoryException))
        {
            // Preview never downloads a side model. A missing or invalid local header gives no guarantee.
            return null;
        }
    }

    internal static FastFramesEncoder? Read(string path)
    {
        SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
        return FromDescriptors(header.Tensors, header.FileLength, T5TextEncoderConfig.Umt5Xxl);
    }

    internal static FastFramesEncoder? FromDescriptors(IReadOnlyDictionary<string, SafeTensorDescriptor> tensors,
        long mapped, T5TextEncoderConfig config)
    {
        if (!config.UsePerLayerPositionBias || !config.GatedFeedForward) return null;

        int verified = 0;
        long retained = 0;
        long preload = 0;
        long cpuProjection = 0;
        bool FloatWeight(string name, TensorShape shape)
        {
            if (!tensors.TryGetValue(name, out SafeTensorDescriptor? tensor) || tensor.Shape != shape) return false;
            if (tensor.DType != DType.F32)
            {
                if (tensor.DType != DType.F16 && tensor.DType != DType.BF16) return false;
                retained = checked(retained + DType.F32.ComputeByteCount(shape.ElementCount));
            }
            preload = checked(preload + DType.F32.ComputeByteCount(shape.ElementCount));
            verified++;
            return true;
        }

        // ApplyFp8ScaledDequant attaches each scalar to its mapped matrix. A row or block scale
        // could take a different conversion path, so it must not inherit this profile.
        bool Projection(string name, int rows, int columns)
        {
            if (!tensors.TryGetValue(name + ".weight", out SafeTensorDescriptor? matrix)
                || matrix.DType != DType.F8E4M3 || matrix.Shape != new TensorShape(rows, columns)
                || !tensors.TryGetValue(name + ".scale_weight", out SafeTensorDescriptor? scale)
                || scale.DType != DType.F32 || scale.Shape.Rank != 0 || scale.Shape.ElementCount != 1)
                return false;
            cpuProjection = Math.Max(cpuProjection, checked(matrix.Shape.ElementCount * sizeof(float)));
            preload = checked(preload + matrix.ByteLength);
            verified += 2;
            return true;
        }

        int width = config.DModel;
        int attention = checked(config.DKv * config.NumHeads);
        if (!FloatWeight("shared.weight", new TensorShape(config.VocabSize, width))
            || !FloatWeight("encoder.final_layer_norm.weight", new TensorShape(width))) return null;
        for (int i = 0; i < config.NumLayers; i++)
        {
            string block = $"encoder.block.{i}.layer.";
            string self = block + "0.SelfAttention.";
            string dense = block + "1.DenseReluDense.";
            if (!FloatWeight(block + "0.layer_norm.weight", new TensorShape(width))
                || !FloatWeight(block + "1.layer_norm.weight", new TensorShape(width))
                || !FloatWeight(self + "relative_attention_bias.weight", new TensorShape(config.RelativeAttentionNumBuckets, config.NumHeads))
                || !Projection(self + "q", attention, width) || !Projection(self + "k", attention, width)
                || !Projection(self + "v", attention, width) || !Projection(self + "o", width, attention)
                || !Projection(dense + "wi_0", config.DFf, width) || !Projection(dense + "wi_1", config.DFf, width)
                || !Projection(dense + "wo", width, config.DFf)) return null;
        }
        if (tensors.TryGetValue("scaled_fp8", out SafeTensorDescriptor? marker))
        {
            if (marker.DType != DType.F8E4M3 || marker.Shape != new TensorShape(0)) return null;
            verified++;
        }
        if (tensors.TryGetValue("spiece_model", out SafeTensorDescriptor? tokenizer))
        {
            if (tokenizer.DType != DType.U8 || tokenizer.Shape.Rank != 1) return null;
            verified++;
        }
        if (verified != tensors.Count) return null;

        // Each cast writes directly into its final buffer. The projection matrices stay packed.
        // Use the live encoder's cache geometry, with no data loaded and no bias tensors allocated.
        using T5TextEncoder empty = new(config);
        return new FastFramesEncoder(mapped, retained, retained, MissingPromptBytes(empty), cpuProjection) { PreloadBytes = preload };
    }
}
