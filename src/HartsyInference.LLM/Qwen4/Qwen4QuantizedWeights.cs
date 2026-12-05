using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;
using HartsyInference.ModelAssets.BlockScale;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Decodes the two quantized checkpoint layouts the Qwen4 host reference reads into F32, with the codecs that already
/// decode them: block-scaled FP8 (<see cref="Fp8BlockF32Codec"/>, official <c>Qwen/Qwen4-35B-A3B-FP8</c>) and ModelOpt NVFP4
/// (<see cref="ModelOptNvfp4Codec"/>: <c>weight</c> packed U8, <c>weight_scale</c> E4M3 per 16, <c>weight_scale_2</c> F32 scalar).
/// Both decode on the CPU to F32, so a quantized checkpoint costs F32 host memory (see <see cref="Qwen4TextModel.MaxHostWeightBytes"/>).
/// Anything else (a 3-D stacked FP8 or NVFP4 tensor, a ComfyUI NVFP4 group, a missing companion) is refused by name.</summary>
internal static class Qwen4QuantizedWeights
{
    /// <summary>The safetensors dtype of a block-FP8 weight.</summary>
    internal const string Fp8Dtype = "F8_E4M3";

    /// <summary>The safetensors dtype of an NVFP4 packed weight (two e2m1 values per byte).</summary>
    internal const string Nvfp4PackedDtype = "U8";

    /// <summary>Companion of a block-FP8 weight <c>X.weight</c>: <c>X.weight_scale_inv</c>, the F32 grid <c>w = e4m3(q) * scale_inv</c>.</summary>
    internal const string Fp8ScaleSuffix = "_scale_inv";

    /// <summary>Companion of an NVFP4 weight <c>X.weight</c>: <c>X.weight_scale</c>, the E4M3 scale of each 16-wide block.</summary>
    internal const string Nvfp4ScaleSuffix = "_scale";

    /// <summary>Companion of an NVFP4 weight <c>X.weight</c>: <c>X.weight_scale_2</c>, the scalar F32 global scale.</summary>
    internal const string Nvfp4GlobalSuffix = "_scale_2";

    /// <summary>Decodes block-FP8 <paramref name="key"/> (<c>[rows, cols]</c> F8_E4M3) with its <c>weight_scale_inv</c> grid from the
    /// file set <paramref name="files"/> into F32 row-major values.</summary>
    internal static float[] ReadFp8Block(IReadOnlyDictionary<string, SafeTensorFile> files, string key, int blockRows, int blockCols)
    {
        string scaleKey = key + Fp8ScaleSuffix;
        if (!files.TryGetValue(scaleKey, out SafeTensorFile? scaleFile))
            throw new InvalidDataException($"Block-FP8 weight '{key}' has no '{scaleKey}' grid; a quantized weight without its scale is refused.");
        int[] shape = files[key].ShapeOf(key);
        if (shape.Length != 2)
            throw new InvalidDataException(
                $"Block-FP8 weight '{key}' has rank {shape.Length}; the Qwen4 reader decodes per-matrix rank-2 weights, not stacked tensors.");
        byte[] packed = files[key].ReadRawBytes(key, out _);
        float[] grid = scaleFile.ReadF32(scaleKey, out int[] gridShape);
        int gridRows = (shape[0] + blockRows - 1) / blockRows, gridCols = (shape[1] + blockCols - 1) / blockCols;
        if (gridShape.Length != 2 || gridShape[0] != gridRows || gridShape[1] != gridCols)
            throw new InvalidDataException(
                $"Block-FP8 weight '{key}' [{shape[0]}, {shape[1]}] with {blockRows}x{blockCols} blocks needs a '{scaleKey}' grid of "
                + $"[{gridRows}, {gridCols}], not [{string.Join(", ", gridShape)}].");
        float[] dest = new float[(long)shape[0] * shape[1]];
        Fp8BlockF32Codec.Dequantize(packed, shape[0], shape[1], grid, blockRows, blockCols, dest);
        return dest;
    }

    /// <summary>Decodes ModelOpt NVFP4 <paramref name="key"/> (<c>[rows, cols / 2]</c> U8) with its <c>weight_scale</c>
    /// (<c>[rows, cols / 16]</c> F8_E4M3) and <c>weight_scale_2</c> (scalar F32) into F32 row-major values.</summary>
    internal static float[] ReadNvfp4(IReadOnlyDictionary<string, SafeTensorFile> files, string key)
    {
        string scaleKey = key + Nvfp4ScaleSuffix, globalKey = key + Nvfp4GlobalSuffix;
        // A ComfyUI group carries its own layer config and a different byte layout: decoding it as ModelOpt would scramble it, so it is refused.
        if (files.ContainsKey(key[..^".weight".Length] + ".comfy_quant"))
            throw new InvalidDataException($"NVFP4 weight '{key}' is ComfyUI layout (it has a .comfy_quant blob); only the ModelOpt layout is decoded.");
        if (!files.TryGetValue(scaleKey, out SafeTensorFile? scaleFile) || !files.TryGetValue(globalKey, out SafeTensorFile? globalFile))
            throw new InvalidDataException($"NVFP4 weight '{key}' needs '{scaleKey}' and '{globalKey}' (ModelOpt layout); the packed weight alone is refused.");
        if (scaleFile.DtypeOf(scaleKey) != "F8_E4M3")
            throw new InvalidDataException($"NVFP4 scale '{scaleKey}' is {scaleFile.DtypeOf(scaleKey)}; the ModelOpt layout stores it as F8_E4M3.");
        int[] shape = files[key].ShapeOf(key);
        int[] scaleShape = scaleFile.ShapeOf(scaleKey);
        if (shape.Length != 2 || scaleShape.Length != 2 || scaleShape[0] != shape[0] || scaleShape[1] * 16L != shape[1] * 2L)
            throw new InvalidDataException(
                $"NVFP4 weight '{key}' {shape[0]}x{shape[1]} bytes with scale {scaleShape[0]}x{scaleShape[1]} is not the ModelOpt "
                + "[rows, cols/2] and [rows, cols/16] layout.");
        byte[] packed = files[key].ReadRawBytes(key, out _);
        byte[] scale = scaleFile.ReadRawBytes(scaleKey, out _);
        float[] global = globalFile.ReadF32(globalKey, out int[] globalShape);
        if (globalShape.Length > 1 || global.Length != 1)
            throw new InvalidDataException($"NVFP4 global scale '{globalKey}' must be a scalar.");

        long rows = shape[0], cols = shape[1] * 2L;
        using Tensor scaleT = new(new TensorShape(rows, cols / 16), DType.F8E4M3);
        scale.AsSpan().CopyTo(scaleT.AsSpan<byte>());
        using Tensor globalT = new(new TensorShape(1), DType.F32);
        globalT.AsSpan<float>()[0] = global[0];
        QuantRecipe recipe = new()
        {
            Encoding = QuantEncoding.Nvfp4,
            Geometry = new BlockGeometry(1, 16),
            ScaleDType = DType.F8E4M3,
            LogicalRows = rows,
            LogicalCols = cols,
            Scale = scaleT,
            GlobalScale = globalT,
        };
        float[] dest = new float[rows * cols];
        ModelOptNvfp4Codec.DequantRows(packed, recipe, 0, rows, dest);
        return dest;
    }
}
