using HartsyInference.Audio.Watermark.SilentCipher;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Tests.Watermark;

/// <summary>Deterministic random weights for a SilentCipher of a few bins, in the layout of the real checkpoints (<c>module.main.{i}.{conv,gate,bn}</c>), so the
/// signal path and the tiling can be tested without the 12 MB of real weights.</summary>
internal static class TinySilentCipher
{
    /// <summary>64-point windows (33 bins), a 16-row message band, the real checkpoint's layer counts, and a 9-symbol row (two payload bytes and the terminator).</summary>
    internal static SilentCipherConfig Config { get; } = new()
    {
        SampleRate = 8000,
        NFft = 64,
        HopLength = 32,
        MessageBandSize = 16,
        MessageDim = 5,
        MessageLength = 9,   // two payload bytes: 8 symbols and the terminator
        EncoderLayers = 3,
        CarrierDecoderLayers = 4,
    };

    internal static float[] Wave(int n, int seed = 1)
    {
        Random rng = new(seed);
        float[] x = new float[n];
        for (int i = 0; i < n; i++) x[i] = 0.3f * MathF.Sin(i * 0.21f) + 0.2f * MathF.Sin(i * 0.9f + 1f) + 0.05f * (float)(rng.NextDouble() - 0.5);
        return x;
    }

    internal static SilentCipherModel Model(int seed = 7, bool embedder = true, bool detector = true)
    {
        Random rng = new(seed);
        SilentCipherConfig c = Config;
        Dictionary<string, Tensor>? enc = null, dec = null, msg = null;
        if (embedder)
        {
            enc = [];
            Layer(enc, rng, "module.main.0", 1, 32, 3);
            Layer(enc, rng, "module.main.1", 32, 32, 3);
            Layer(enc, rng, "module.main.2", 32, 32, 3);
            enc["module.linear.weight"] = Filled(rng, [c.MessageBandSize, c.MessageDim], -0.5f, 0.5f);
            enc["module.linear.bias"] = Filled(rng, [c.MessageBandSize], -0.2f, 0.2f);
            dec = [];
            Layer(dec, rng, "module.main.0", 96, 96, 3);
            Layer(dec, rng, "module.main.1", 96, 96, 3);
            Layer(dec, rng, "module.main.2", 96, 96, 3);
            Layer(dec, rng, "module.main.3", 96, 1, 1);
        }

        if (detector)
        {
            msg = [];
            Layer(msg, rng, "module.main.1", 1, 8, 3);
            Layer(msg, rng, "module.main.3", 8, 8, 3);
            Layer(msg, rng, "module.main.5", 8, c.MessageDim, 3);
            msg["module.linear.weight"] = Filled(rng, [1, c.MessageBandSize], -0.5f, 0.5f);
            msg["module.linear.bias"] = Filled(rng, [1], -0.1f, 0.1f);
        }

        return SilentCipherModel.FromWeights(c, enc, dec, msg);
    }

    private static void Layer(Dictionary<string, Tensor> w, Random rng, string key, int inC, int outC, int k)
    {
        float s = 1f / MathF.Sqrt(inC * k * k);
        w[$"{key}.conv.weight"] = Filled(rng, [outC, inC, k, k], -s, s);
        w[$"{key}.conv.bias"] = Filled(rng, [outC], -0.1f, 0.1f);
        w[$"{key}.gate.weight"] = Filled(rng, [outC, inC, k, k], -s, s);
        w[$"{key}.gate.bias"] = Filled(rng, [outC], -0.1f, 0.1f);
        w[$"{key}.bn.weight"] = Filled(rng, [outC], 0.5f, 1.5f);
        w[$"{key}.bn.bias"] = Filled(rng, [outC], -0.2f, 0.2f);
        w[$"{key}.bn.running_mean"] = Filled(rng, [outC], -0.1f, 0.1f);
        w[$"{key}.bn.running_var"] = Filled(rng, [outC], 0.5f, 1.5f);
    }

    private static Tensor Filled(Random rng, long[] shape, float lo, float hi)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        Span<float> d = t.AsSpan<float>();
        for (int i = 0; i < d.Length; i++) d[i] = lo + (hi - lo) * (float)rng.NextDouble();
        return t;
    }
}
