namespace HartsyInference.Audio.Io;

/// <summary>Mono PCM16 little-endian &lt;-&gt; float32 (&#177;1) conversion.</summary>
public static class Pcm16
{
    /// <summary>Decode complete little-endian samples.</summary>
    public static float[] ToFloat(ReadOnlySpan<byte> bytes)
    {
        int count = bytes.Length / 2;
        float[] result = new float[count];
        for (int i = 0; i < count; i++)
        {
            short sample = (short)(bytes[i * 2] | (bytes[(i * 2) + 1] << 8));
            result[i] = sample / 32768f;
        }
        return result;
    }

    /// <summary>Round and saturate each normalized sample.</summary>
    public static byte[] ToBytes(ReadOnlySpan<float> samples)
    {
        byte[] result = new byte[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            short sample = (short)Math.Clamp(MathF.Round(samples[i] * 32767f), short.MinValue, short.MaxValue);
            result[i * 2] = (byte)(sample & 0xFF);
            result[(i * 2) + 1] = (byte)((sample >> 8) & 0xFF);
        }
        return result;
    }
}
