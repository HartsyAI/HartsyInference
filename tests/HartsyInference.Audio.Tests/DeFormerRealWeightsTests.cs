using HartsyInference.Audio.Models.DeFormer;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine;
using HartsyInference.ModelAssets.PyTorch;
using Xunit;

namespace HartsyInference.Audio.Tests;

/// <summary>Opt-in comparison of a stereo diagnostic tensor with the corresponding upstream tensor dump.</summary>
public sealed class DeFormerRealWeightsTests
{
    [Fact]
    public void SeparateDiagnosticSegment()
    {
        string? path = Environment.GetEnvironmentVariable("DEFORMER_CHECKPOINT");
        if (string.IsNullOrWhiteSpace(path)) return;
        using IBackend backend = BackendFactory.Create(Environment.GetEnvironmentVariable("DEFORMER_DEVICE") ?? "cpu");
        (Dictionary<string, Tensor> weights, IDisposable owner) = PytorchEnvelopeReader.Read(path, "model", "", DType.F32);
        using (owner)
        {
            DeFormerNetwork model = new(backend, weights);
            float[] left = new float[DeFormerSpectrum.Segment];
            float[] right = new float[left.Length];
            left[0] = 0.75f;
            left[^1] = -0.375f;
            right[1] = 0.625f;
            right[^2] = -0.5f;
            string? input = Environment.GetEnvironmentVariable("DEFORMER_INPUT");
            if (!string.IsNullOrWhiteSpace(input))
            {
                using BinaryReader fixture = new(File.OpenRead(input));
                for (int i = 0; i < left.Length; i++) left[i] = fixture.ReadSingle();
                for (int i = 0; i < right.Length; i++) right[i] = fixture.ReadSingle();
                Assert.Equal(fixture.BaseStream.Length, fixture.BaseStream.Position);
            }
            (float[] Left, float[] Right)[] stems = model.Separate(DeFormerSpectrum.Encode(left, right), CancellationToken.None);
            Assert.Equal(12, stems.Length);
            string? reference = Environment.GetEnvironmentVariable("DEFORMER_REFERENCE");
            using BinaryReader? reader = string.IsNullOrWhiteSpace(reference) ? null : new BinaryReader(File.OpenRead(reference));
            for (int i = 0; i < stems.Length; i++)
            {
                foreach (float[] data in new[] { stems[i].Left, stems[i].Right })
                {
                    Assert.Equal(left.Length, data.Length);
                    double sum = 0, energy = 0, dot = 0, actual = 0;
                    foreach (float sample in data)
                    {
                        Assert.True(float.IsFinite(sample));
                        if (reader is null) continue;
                        float target = reader.ReadSingle();
                        double error = sample - target;
                        sum += error * error;
                        energy += target * target;
                        dot += target * sample;
                        actual += sample * sample;
                    }
                    if (reader is not null)
                    {
                        Console.WriteLine($"source {i} rms {Math.Sqrt(sum / data.Length):G5} cosine {dot / Math.Sqrt(actual * energy):F6}");
                    }
                }
            }
            if (reader is not null) Assert.Equal(reader.BaseStream.Length, reader.BaseStream.Position);
        }
    }
}
