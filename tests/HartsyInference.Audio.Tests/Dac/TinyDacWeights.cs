using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Tests.Dac;

/// <summary>Deterministic tiny descript-layout DAC weights and a test wave, shared by the DAC codec tests.</summary>
internal static class TinyDacWeights
{
    internal static float[] Wave(int n)
    {
        float[] x = new float[n];
        for (int i = 0; i < n; i++) x[i] = 0.5f * MathF.Sin(i * 0.37f) + 0.2f * MathF.Sin(i * 1.9f);
        return x;
    }

    /// <summary>A tiny descript-layout state dict (encoder, bottleneck, decoder) with deterministic random values.</summary>
    internal static Dictionary<string, Tensor> Weights(int seed)
    {
        Random rng = new(seed);
        Dictionary<string, Tensor> w = [];

        void Conv(string key, int outCh, int inCh, int kernel, bool transposed = false)
        {
            // weight_g sits on dim 0 of the stored weight: out channels for a conv, in channels for a transposed conv.
            int rows = transposed ? inCh : outCh;
            w[$"{key}.weight_g"] = Filled(rng, [rows, 1, 1], 0.5f, 1.0f);
            w[$"{key}.weight_v"] = Filled(rng, transposed ? [inCh, outCh, kernel] : [outCh, inCh, kernel], -0.4f, 0.4f);
            w[$"{key}.bias"] = Filled(rng, [outCh], -0.1f, 0.1f);
        }

        void Snake(string key, int channels) => w[$"{key}.alpha"] = Filled(rng, [1, channels, 1], 0.6f, 1.4f);

        void Unit(string key, int dim, int kernel)
        {
            Snake($"{key}.block.0", dim);
            Conv($"{key}.block.1", dim, dim, kernel);
            Snake($"{key}.block.2", dim);
            Conv($"{key}.block.3", dim, dim, 1);
        }

        // Encoder: stem, two stages (three units, Snake, strided conv), final Snake and projection to 16.
        Conv("encoder.block.0", 4, 1, 7);
        int dim = 4;
        int[] strides = [2, 2];
        for (int i = 0; i < 2; i++)
        {
            int inner = dim;
            dim *= 2;
            for (int j = 0; j < 3; j++) Unit($"encoder.block.{i + 1}.block.{j}", inner, 7);
            Snake($"encoder.block.{i + 1}.block.3", inner);
            Conv($"encoder.block.{i + 1}.block.4", dim, inner, 2 * strides[i]);
        }
        Snake("encoder.block.3", 16);
        Conv("encoder.block.4", 16, 16, 3);

        // Bottleneck: in_proj to mean and scale (2 * 3), out_proj back to 16.
        Conv("quantizer.in_proj", 6, 16, 1);
        Conv("quantizer.out_proj", 16, 3, 1);

        // Decoder: stem, two stages (Snake, transposed conv, three units), final Snake and output conv.
        Conv("decoder.model.0", 16, 16, 7);
        int d = 16;
        for (int i = 0; i < 2; i++)
        {
            Snake($"decoder.model.{i + 1}.block.0", d);
            Conv($"decoder.model.{i + 1}.block.1", d / 2, d, 2 * 2, transposed: true);
            for (int j = 0; j < 3; j++) Unit($"decoder.model.{i + 1}.block.{j + 2}", d / 2, 7);
            d /= 2;
        }
        Snake("decoder.model.3", d);
        Conv("decoder.model.4", 1, d, 7);
        return w;
    }

    internal static Tensor Filled(Random rng, int[] shape, float low, float high)
    {
        long[] dims = [.. shape.Select(s => (long)s)];
        Tensor t = new(new TensorShape(dims), DType.F32);
        Span<float> span = t.AsSpan<float>();
        for (int i = 0; i < span.Length; i++) span[i] = low + (high - low) * (float)rng.NextDouble();
        return t;
    }
}
