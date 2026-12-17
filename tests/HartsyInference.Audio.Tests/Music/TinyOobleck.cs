using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A decoder-only Oobleck checkpoint with random weights, small enough to decode on a CPU in milliseconds.</summary>
internal static class TinyOobleck
{
    internal static OobleckConfig Config => ConfigWith(4);

    /// <summary>The same two-stage shape at a wider <paramref name="channels"/> stem, for a test that needs weights worth measuring.</summary>
    internal static OobleckConfig ConfigWith(int channels, int inputChannels = 4) => new()
    {
        EncoderHiddenSize = 8,
        DownsamplingRatios = [2, 2],
        ChannelMultiples = [1, 2],
        DecoderChannels = channels,
        DecoderInputChannels = inputChannels,
        AudioChannels = 2,
    };

    /// <summary>The decoder's weights in <paramref name="dtype"/>; <paramref name="omit"/> leaves one key out.</summary>
    internal static Dictionary<string, Tensor> Weights(DType dtype, string? omit = null, int channels = 4, int inputChannels = 4, int seed = 7)
    {
        Random random = new(seed);
        Dictionary<string, Tensor> w = [];
        void Add(string key, params long[] dims)
        {
            if (key == omit) return;
            using Tensor f32 = new(new TensorShape(dims), DType.F32);
            Span<float> values = f32.AsSpan<float>();
            for (int i = 0; i < values.Length; i++) values[i] = 0.2f * (float)(random.NextDouble() - 0.5);
            w[key] = dtype == DType.F32 ? Copy(f32) : f32.CastTo(dtype);
        }
        void Conv(string prefix, long outCh, long inCh, long kernel, bool bias = true)
        {
            Add($"{prefix}.weight_g", outCh, 1, 1);
            Add($"{prefix}.weight_v", outCh, inCh, kernel);
            if (bias) Add($"{prefix}.bias", outCh);
        }
        void Snake(string prefix, long dim)
        {
            Add($"{prefix}.alpha", 1, dim, 1);
            Add($"{prefix}.beta", 1, dim, 1);
        }

        long[] dims = [2 * channels, channels, channels];
        Conv("decoder.layers.0", dims[0], inputChannels, 7);
        for (int i = 0; i < 2; i++)
        {
            string block = $"decoder.layers.{i + 1}";
            Snake($"{block}.layers.0", dims[i]);
            // A transpose conv's weight is [in, out, kernel] and its norm runs per input channel.
            Add($"{block}.layers.1.weight_g", dims[i], 1, 1);
            Add($"{block}.layers.1.weight_v", dims[i], dims[i + 1], 4);
            Add($"{block}.layers.1.bias", dims[i + 1]);
            for (int unit = 0; unit < 3; unit++)
            {
                string prefix = $"{block}.layers.{unit + 2}";
                Snake($"{prefix}.layers.0", dims[i + 1]);
                Conv($"{prefix}.layers.1", dims[i + 1], dims[i + 1], 7);
                Snake($"{prefix}.layers.2", dims[i + 1]);
                Conv($"{prefix}.layers.3", dims[i + 1], dims[i + 1], 1);
            }
        }
        Snake("decoder.layers.3", dims[2]);
        Conv("decoder.layers.4", 2, dims[2], 7, bias: false);
        return w;
    }

    internal static void DisposeAll(Dictionary<string, Tensor> weights)
    {
        foreach (Tensor tensor in weights.Values) tensor.Dispose();
    }

    /// <summary>Latents <c>[1, 4, frames]</c> of small deterministic values.</summary>
    internal static Tensor Latent(int frames, int channels = 4)
    {
        Tensor latent = new(new TensorShape(1, channels, frames), DType.F32);
        Span<float> values = latent.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Sin(i * 0.37f);
        return latent;
    }

    private static Tensor Copy(Tensor source)
    {
        Tensor copy = new(source.Shape, DType.F32);
        source.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
        return copy;
    }
}
