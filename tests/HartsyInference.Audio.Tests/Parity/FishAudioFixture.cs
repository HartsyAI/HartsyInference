using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Tests.Parity;

/// <summary>Reproduce the small deterministic audio towers used by the Fish numerical references.</summary>
internal static class FishAudioFixture
{
    internal static void Populate(IEnumerable<(string Key, long[] Shape)> shapes, Dictionary<string, Tensor> weights)
    {
        foreach ((string key, long[] shape) in shapes)
        {
            Tensor value = new(new TensorShape(shape), DType.F32);
            weights.Add($"audio_encoder.{key}", value);
            Fill(key, value.AsSpan<float>());
        }
    }

    internal static float[] TestSignal()
    {
        float[] samples = new float[48001];
        for (int i = 0; i < samples.Length; i++)
        {
            if (i < 2000 || i is > 22000 and < 24500) continue;
            int shift = i < 16000 ? 3 : i < 32000 ? 6 : 4;
            samples[i] = (((i * 73L + i * 13L * i) % 65521 - 32760) >> shift) / 32768f;
        }
        return samples;
    }

    internal static void Fill(string key, Span<float> values)
    {
        uint state = 17;
        foreach (char ch in key) state = unchecked(state * 31 + ch);
        float offset = key.EndsWith("norm.weight", StringComparison.Ordinal) || key == "ln_post.weight" ? 1f : 0f;
        float scale = key == "mel" ? 8f : 1f;
        for (int i = 0; i < values.Length; i++)
        {
            state = unchecked(1664525u * state + 1013904223u);
            values[i] = offset + scale * ((int)(state >> 16) - 32768) / 131072f;
        }
    }
}
