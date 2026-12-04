using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;

namespace HartsyInference.LLM.Tests.Ming;

/// <summary>Shared test helper: the upstream tiny Ming-Image checkpoint (<c>Fixtures/Ming/model.safetensors</c>, mllm layout) converted to the
/// Comfy-Org text-encoder layout the production mapper reads (<c>thinker.</c> keys, fused expert stacks). The conversion matches
/// <c>BailingMoeV2TinyParityTests.ComfyTensors</c>; it is kept here so the Ming tests do not depend on a PR 1 test class.</summary>
public static class MingTinyCheckpoint
{
    /// <summary>The tiny config's layer count (<c>config.json</c>, 20 layers).</summary>
    public const int Layers = 20;

    /// <summary>How a weight of the fixture's checkpoint is stored in the Comfy-layout dictionary.</summary>
    public enum Storage { F32, Int8, Dequantised }

    /// <summary>The fixture's tiny checkpoint in the Comfy-Org text-encoder layout: <c>thinker.</c> keys, <c>mlp.gate.proj.weight</c>, and the fused
    /// expert stacks <c>gate_up_proj</c> (each expert's gate rows, then its up rows) and <c>down_proj</c>. <see cref="Storage.Int8"/> quantises the
    /// stacks and the fused QKV per row (int8 tensorwise); <see cref="Storage.Dequantised"/> gives the same quantised values as F32.</summary>
    public static Dictionary<string, Tensor> ComfyTensors(SafeTensorFile file, Storage storage)
    {
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal);
        const int experts = 8, inter = 32, hidden = 64;
        foreach (string key in file.Keys)
        {
            if (key == "query_tokens" || key.Contains(".mlp.audio_gate.", StringComparison.Ordinal) || key.Contains(".mlp.experts.", StringComparison.Ordinal)) continue;
            string name = key switch
            {
                "model.word_embeddings.weight" => "thinker.embed_tokens.weight",
                "model.norm.weight" => "thinker.norm.weight",
                _ => "thinker." + key["model.".Length..].Replace(".mlp.gate.weight", ".mlp.gate.proj.weight", StringComparison.Ordinal)
                    .Replace(".mlp.image_gate.weight", ".mlp.image_gate.proj.weight", StringComparison.Ordinal),
            };
            float[] data = file.ReadF32(key, out int[] shape);
            AddWeight(tensors, name, data, shape, name.EndsWith(".attention.query_key_value.weight", StringComparison.Ordinal) ? storage : Storage.F32);
        }
        for (int layer = 0; layer < Layers; layer++)
        {
            string p = $"model.layers.{layer}.mlp.experts.";
            if (!file.Keys.Contains($"{p}0.gate_proj.weight")) continue;
            float[] gateUp = new float[experts * 2 * inter * hidden], down = new float[experts * hidden * inter];
            for (int e = 0; e < experts; e++)
            {
                file.ReadF32($"{p}{e}.gate_proj.weight", out _).CopyTo(gateUp, e * 2 * inter * hidden);
                file.ReadF32($"{p}{e}.up_proj.weight", out _).CopyTo(gateUp, (e * 2 + 1) * inter * hidden);
                file.ReadF32($"{p}{e}.down_proj.weight", out _).CopyTo(down, e * hidden * inter);
            }
            string stem = $"thinker.layers.{layer}.mlp.experts.";
            AddWeight(tensors, stem + "gate_up_proj.weight", gateUp, [experts, 2 * inter, hidden], storage);
            AddWeight(tensors, stem + "down_proj.weight", down, [experts, hidden, inter], storage);
        }
        return tensors;
    }

    /// <summary>Stores one weight. Int8 quantises it through <see cref="Int8ConvRotCodec.QuantizeFromF32"/> (unrotated, per-row scales).</summary>
    private static void AddWeight(Dictionary<string, Tensor> tensors, string name, float[] data, int[] shape, Storage storage)
    {
        if (storage == Storage.F32)
        {
            tensors.Add(name, F32(data, shape));
            return;
        }
        int cols = shape[^1], rows = data.Length / cols;
        using Tensor values = F32(data, [rows, cols]);
        (Tensor weight, Tensor rowScale) = Int8ConvRotCodec.QuantizeFromF32(values, 0);
        using (weight)
        using (rowScale)
        {
            if (storage == Storage.Dequantised)
            {
                using Tensor grid = Int8ConvRotCodec.DequantToF32Exact(weight, rowScale);
                tensors.Add(name, F32(grid.AsReadOnlySpan<float>().ToArray(), shape));
                return;
            }
            Tensor stored = new(new TensorShape(shape.Select(static d => (long)d).ToArray()), DType.I8);
            weight.AsReadOnlySpan<sbyte>().CopyTo(stored.AsSpan<sbyte>());
            tensors.Add(name, stored);
            string stem = name[..^".weight".Length];
            tensors.Add(stem + ".weight_scale", F32(rowScale.AsReadOnlySpan<float>().ToArray(), [rows, 1]));
            byte[] descriptor = System.Text.Encoding.UTF8.GetBytes("{\"format\":\"int8_tensorwise\"}");
            Tensor d = new(new TensorShape(descriptor.Length), DType.U8);
            descriptor.CopyTo(d.AsSpan<byte>());
            tensors.Add(stem + ".comfy_quant", d);
        }
    }

    private static Tensor F32(float[] data, int[] shape)
    {
        Tensor t = new(new TensorShape(shape.Select(static d => (long)d).ToArray()), DType.F32);
        data.CopyTo(t.AsSpan<float>());
        return t;
    }
}
