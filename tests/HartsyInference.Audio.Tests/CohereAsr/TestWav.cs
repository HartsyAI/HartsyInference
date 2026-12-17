using Xunit;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>Reads the 16-bit mono 16 kHz WAV clips the Cohere Transcribe real-weight tests keep beside the checkpoint, and fails on any other format.</summary>
internal static class TestWav
{
    /// <summary>The samples of the <c>data</c> chunk, scaled to [-1, 1).</summary>
    internal static float[] Read16k(string path)
    {
        using FileStream stream = File.OpenRead(path);
        using BinaryReader reader = new(stream);
        reader.ReadBytes(12);
        int sampleRate = 0, channels = 0, bits = 0;
        while (stream.Position + 8 <= stream.Length)
        {
            string id = new(reader.ReadChars(4));
            int size = reader.ReadInt32();
            if (id == "fmt ")
            {
                reader.ReadInt16();
                channels = reader.ReadInt16();
                sampleRate = reader.ReadInt32();
                reader.ReadInt32();
                reader.ReadInt16();
                bits = reader.ReadInt16();
                reader.ReadBytes(size - 16);
            }
            else if (id == "data")
            {
                Assert.Equal(16_000, sampleRate);
                Assert.Equal(1, channels);
                Assert.Equal(16, bits);
                float[] samples = new float[size / 2];
                for (int i = 0; i < samples.Length; i++)
                {
                    samples[i] = reader.ReadInt16() / 32768f;
                }
                return samples;
            }
            else
            {
                reader.ReadBytes(size);
            }
        }
        throw new InvalidDataException($"{path} has no data chunk.");
    }
}
