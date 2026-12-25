using HartsyInference.Audio.Models.DeFormer;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Engine;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Audio.Tests;

/// <summary>Opt-in comparison of a stereo diagnostic tensor with an upstream FP32 dump using the CPU inverse FFT.</summary>
[Trait("Category", "Integration")]
public sealed class DeFormerRealWeightsTests
{
    [RealWeightsFact("DEFORMER_CHECKPOINT", "DEFORMER_SPEECH")]
    public async Task SeparateSpeechClip()
    {
        string path = RealWeightsFactAttribute.Resource("DEFORMER_CHECKPOINT");
        string fixture = RealWeightsFactAttribute.Resource("DEFORMER_SPEECH");
        using InferenceEngine engine = new(Environment.GetEnvironmentVariable("DEFORMER_DEVICE") ?? "cpu");
        StemSeparatorInfo model = ModelCatalog.StemSeparators.Single(item => item.Id == Path.GetFileNameWithoutExtension(path));
        ModelSpec spec = new() { Requested = "deformer", Variant = model.Id, Modality = Modality.Fx, LocalPath = path };
        AudioClip input = new() { Data = File.ReadAllBytes(fixture), Format = "wav" };
        (float[] original, _) = AudioClipCodec.DecodeStereo(input, model.SampleRate);
        StemsResult result = await engine.Fx.SeparateAsync(spec, new FxSeparateRequest { Audio = input });
        Assert.Equal(model.Sources, result.Stems.Keys);
        Assert.Equal(model.SampleRate, result.SampleRate);
        Assert.Equal("wav", result.Format);
        Dictionary<string, double> energy = [];
        foreach ((string name, byte[] bytes) in result.Stems)
        {
            AudioClip clip = new() { Data = bytes, Format = result.Format };
            (float[] left, float[] right) = AudioClipCodec.DecodeStereo(clip, result.SampleRate);
            Assert.Equal(original.Length, left.Length);
            Assert.Equal(original.Length, right.Length);
            energy[name] = left.Sum(x => (double)x * x) + right.Sum(x => (double)x * x);
        }
        Assert.True(energy["vocals"] > 0);
        Assert.Equal("vocals", energy.MaxBy(item => item.Value).Key);
        Console.WriteLine($"speech samples {original.Length}, vocal fraction {energy["vocals"] / energy.Values.Sum():P3}");
    }

    [RealWeightsFact("DEFORMER_CHECKPOINT", "DEFORMER_INPUT", "DEFORMER_REFERENCE")]
    public void SeparateDiagnosticSegment()
    {
        string path = RealWeightsFactAttribute.Resource("DEFORMER_CHECKPOINT");
        string input = RealWeightsFactAttribute.Resource("DEFORMER_INPUT");
        string reference = RealWeightsFactAttribute.Resource("DEFORMER_REFERENCE");
        StemSeparatorInfo model = ModelCatalog.StemSeparators.Single(item => item.Id == Path.GetFileNameWithoutExtension(path));
        using InferenceEngine engine = new(Environment.GetEnvironmentVariable("DEFORMER_DEVICE") ?? "cpu");
        using BinaryReader fixture = new(File.OpenRead(input));
        float[] left = new float[DeFormerSpectrum.Segment];
        float[] right = new float[left.Length];
        for (int i = 0; i < left.Length; i++) left[i] = fixture.ReadSingle();
        for (int i = 0; i < right.Length; i++) right[i] = fixture.ReadSingle();
        Assert.Equal(fixture.BaseStream.Length, fixture.BaseStream.Position);
        (float[] Left, float[] Right)[] stems = engine.Fx.SeparateLocal(model, path, left, right);
        Assert.Equal(12, stems.Length);
        using BinaryReader reader = new(File.OpenRead(reference));
        for (int i = 0; i < stems.Length; i++)
        {
            foreach (float[] data in new[] { stems[i].Left, stems[i].Right })
            {
                Assert.Equal(left.Length, data.Length);
                double sum = 0, energy = 0, dot = 0, actual = 0;
                foreach (float sample in data)
                {
                    Assert.True(float.IsFinite(sample));
                    float target = reader.ReadSingle();
                    double error = sample - target;
                    sum += error * error;
                    energy += target * target;
                    dot += target * sample;
                    actual += sample * sample;
                }
                Assert.True(actual > 0 && energy > 0);
                double rms = Math.Sqrt(sum / data.Length);
                double cosine = dot / Math.Sqrt(actual * energy);
                Console.WriteLine($"source {i} rms {rms:G5} cosine {cosine:F9}");
                Assert.InRange(rms, 0, 1e-5);
                Assert.InRange(cosine, 0.9999, 1.000001);
            }
        }
        Assert.Equal(reader.BaseStream.Length, reader.BaseStream.Position);
    }
}
