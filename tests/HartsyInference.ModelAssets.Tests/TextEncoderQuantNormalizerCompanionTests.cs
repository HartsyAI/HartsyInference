using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Nvfp4;
using HartsyInference.ModelAssets.TextEncoders;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>What <see cref="TextEncoderQuantNormalizer"/> does with each scale companion of an fp8 text-encoder weight, in the layout
/// of NVIDIA's ModelOpt FP8 files (<c>nvidia/Qwen3-8B-FP8</c>): the weight scale folds, the activation and KV-cache scales go, and a
/// scale nothing folds (the 128x128-block <c>weight_scale_inv</c> of <c>Qwen/Qwen3-8B-FP8</c>) is refused instead of dropped.</summary>
public sealed class TextEncoderQuantNormalizerCompanionTests : IDisposable
{
    private const string Query = "model.layers.0.self_attn.q_proj";
    private const string Key = "model.layers.0.self_attn.k_proj";
    private const string Value = "model.layers.0.self_attn.v_proj";

    private readonly List<Tensor> _owned = [];

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
    }

    [Fact]
    public void AScalarWeightScaleFoldsAndTheWeightDecodesToTheSource()
    {
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
        float[] source = AddModelOptLinear(file, Query, rows: 8, cols: 16, seed: 1);
        float scale = Scalar(file[Query + ".weight_scale"]);

        Dictionary<string, Tensor> normalized = TextEncoderQuantNormalizer.Normalize(file);

        Tensor weight = normalized[Query + ".weight"];
        Assert.Equal(DType.F8E4M3, weight.DType);
        Assert.Equal(scale, weight.Fp8ScaleFactor);
        // The activation scale is read onto the weight. Nothing an encoder runs uses it: its weights stay off the native fp8 GEMM.
        Assert.Equal(11f, weight.Fp8InputScaleFactor);
        Assert.DoesNotContain(Query + ".weight_scale", normalized.Keys);
        Assert.DoesNotContain(Query + ".input_scale", normalized.Keys);
        using Tensor decoded = weight.CastTo(DType.F32);
        Assert.InRange(RelativeRms(decoded.AsReadOnlySpan<float>(), source), 0.0, 0.04);
    }

    [Fact]
    public void TheKvCacheScalesAreDroppedAndLeaveTheWeightAlone()
    {
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
        AddModelOptLinear(file, Key, rows: 4, cols: 16, seed: 2);
        AddModelOptLinear(file, Value, rows: 4, cols: 16, seed: 3);
        // A value that would show if it were ever multiplied in: the release holds 1.0 on every layer.
        file[Key + ".k_scale"] = Scalar(7f);
        file[Value + ".v_scale"] = Scalar(7f);
        float keyScale = Scalar(file[Key + ".weight_scale"]);
        float valueScale = Scalar(file[Value + ".weight_scale"]);

        Dictionary<string, Tensor> normalized = TextEncoderQuantNormalizer.Normalize(file);

        Assert.DoesNotContain(Key + ".k_scale", normalized.Keys);
        Assert.DoesNotContain(Value + ".v_scale", normalized.Keys);
        Assert.Equal(keyScale, normalized[Key + ".weight"].Fp8ScaleFactor);
        Assert.Equal(valueScale, normalized[Value + ".weight"].Fp8ScaleFactor);
        Assert.Equal([Key + ".weight", Value + ".weight"], normalized.Keys.Order(StringComparer.Ordinal));
    }

    [Fact]
    public void ABlockScaleNothingFoldsIsRefusedByName()
    {
        // Qwen/Qwen3-8B-FP8: the fp8 weight's only scale is weight_scale_inv, one BF16 value per 128x128 block.
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
        AddModelOptLinear(file, Query, rows: 128, cols: 256, seed: 4);
        file.Remove(Query + ".weight_scale");
        file.Remove(Query + ".input_scale");
        Tensor blockScale = Filled(new TensorShape(1, 2), 0.002f).CastTo(DType.BF16);
        _owned.Add(blockScale);
        file[Query + ".weight_scale_inv"] = blockScale;

        NotSupportedException refusal = Assert.Throws<NotSupportedException>(() => TextEncoderQuantNormalizer.Normalize(file));

        Assert.Contains(Query + ".weight_scale_inv", refusal.Message);
        Assert.Contains("unscaled", refusal.Message);
    }

    [Fact]
    public void AnUnknownScaleBesideAFoldedFp8WeightIsStillRefused()
    {
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
        AddModelOptLinear(file, Query, rows: 8, cols: 16, seed: 5);
        file[Query + ".output_scale"] = Scalar(0.5f);

        NotSupportedException refusal = Assert.Throws<NotSupportedException>(() => TextEncoderQuantNormalizer.Normalize(file));

        Assert.Contains(Query + ".output_scale", refusal.Message);
    }

    [Fact]
    public void AScaleNamedTensorBesideAFloatWeightIsNotRefused()
    {
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal)
        {
            [Query + ".weight"] = Filled(new TensorShape(4, 8), 0.25f),
            [Query + ".layer_scale"] = Filled(new TensorShape(4), 1f),
        };

        Dictionary<string, Tensor> normalized = TextEncoderQuantNormalizer.Normalize(file);

        Assert.Equal(2, normalized.Count);
        Assert.Same(file[Query + ".layer_scale"], normalized[Query + ".layer_scale"]);
    }

    /// <summary>ComfyUI's <c>fp8_scaled</c> layout, which encoders ship in today (<c>umt5_xxl_fp8_e4m3fn_scaled</c>,
    /// <c>qwen_2.5_vl_7b_fp8_scaled</c>): <c>scale_weight</c>, <c>scale_input</c> and the <c>scaled_fp8</c> marker all fold or drop,
    /// so nothing is left to refuse.</summary>
    [Fact]
    public void ComfysFp8ScaledLayoutStillLoads()
    {
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
        AddModelOptLinear(file, Query, rows: 8, cols: 16, seed: 6);
        float scale = Scalar(file[Query + ".weight_scale"]);
        file[Query + ".scale_weight"] = Filled(new TensorShape(1), scale);
        file[Query + ".scale_input"] = Filled(new TensorShape(1), 3f);
        file["scaled_fp8"] = Filled(new TensorShape(1), 0f);
        file.Remove(Query + ".weight_scale");
        file.Remove(Query + ".input_scale");

        Dictionary<string, Tensor> normalized = TextEncoderQuantNormalizer.Normalize(file);

        Assert.Equal([Query + ".weight"], normalized.Keys);
        Assert.Equal(scale, normalized[Query + ".weight"].Fp8ScaleFactor);
        Assert.Equal(3f, normalized[Query + ".weight"].Fp8InputScaleFactor);
    }

    /// <summary>A ComfyUI NVFP4 group as the FLUX.2 recipe opens it off Blackwell: unpacked to fp8 by the shared fold before the
    /// encoder's own pass. The fold consumes both of its scales, so the fp8 weight that results has no companion left and loads.</summary>
    [Fact]
    public void AComfyNvfp4GroupUnpackedToFp8StillLoads()
    {
        const int rows = 128, cols = 64;
        Random random = new(8);
        float[] source = new float[rows * cols];
        for (int i = 0; i < source.Length; i++) source[i] = (float)(random.NextDouble() * 2 - 1) * 0.3f;
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal);
        foreach (KeyValuePair<string, Tensor> entry in Nvfp4Codec.QuantizeToComfyCompanions(Query + ".weight", source, rows, cols))
        {
            file[entry.Key] = entry.Value;
            _owned.Add(entry.Value);
        }
        Assert.Equal([Query + ".weight", Query + ".weight_scale", Query + ".weight_scale_2"], file.Keys.Order(StringComparer.Ordinal));

        Dictionary<string, Tensor> opened = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, nvfp4ToFp8: true);
        _owned.AddRange(opened.Values.Except(_owned));
        Dictionary<string, Tensor> normalized = TextEncoderQuantNormalizer.Normalize(opened);

        Tensor weight = Assert.Single(normalized).Value;
        Assert.Equal(DType.F8E4M3, weight.DType);
        using Tensor decoded = weight.CastTo(DType.F32);
        Assert.InRange(RelativeRms(decoded.AsReadOnlySpan<float>(), source), 0.0, 0.2);
    }

    /// <summary>One Linear as ModelOpt writes it: an E4M3 <c>weight</c>, its scalar <c>weight_scale</c> (absmax / 448) and a scalar
    /// <c>input_scale</c>. Returns the float weight it was quantized from.</summary>
    private float[] AddModelOptLinear(Dictionary<string, Tensor> file, string prefix, int rows, int cols, int seed)
    {
        Random random = new(seed);
        using Tensor dense = new(new TensorShape(rows, cols), DType.F32);
        Span<float> values = dense.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() * 2 - 1) * 0.3f;
        float[] source = values.ToArray();

        Tensor packed = CheckpointConvertUtils.QuantizeF32ToFp8Scaled(dense);
        _owned.Add(packed);
        float scale = packed.Fp8ScaleFactor;
        // As read from a file: the scale is a companion tensor, not yet on the weight.
        packed.Fp8ScaleFactor = 1f;
        file[prefix + ".weight"] = packed;
        file[prefix + ".weight_scale"] = Scalar(scale);
        file[prefix + ".input_scale"] = Scalar(11f);
        return source;
    }

    /// <summary>A rank-0 scalar, as the release stores every scale.</summary>
    private Tensor Scalar(float value) => Filled(new TensorShape([]), value);

    private Tensor Filled(TensorShape shape, float value)
    {
        Tensor tensor = new(shape, DType.F32);
        tensor.AsSpan<float>().Fill(value);
        _owned.Add(tensor);
        return tensor;
    }

    private static float Scalar(Tensor tensor) => tensor.AsReadOnlySpan<float>()[0];

    private static double RelativeRms(ReadOnlySpan<float> got, ReadOnlySpan<float> want)
    {
        Assert.Equal(want.Length, got.Length);
        double difference = 0, norm = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = got[i] - want[i];
            difference += d * d;
            norm += (double)want[i] * want[i];
        }
        return Math.Sqrt(difference / norm);
    }
}
