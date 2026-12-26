using HartsyInference.Audio.Models.FishAtd;
using HartsyInference.Audio.Models.Qwen3Asr;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.Parity;

public sealed class FishAtdAudioEncoderParityTests
{
    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void LastFourRowsMatchTheCausalRotaryReference()
    {
        // NumPy F64 oracle. Three 100-frame blocks use separate zero-padded stride-two convolutions,
        // then a single 39-row lower-triangular attention matrix with interleaved frequencies 1 and 0.01.
        // Removing the mask or the rotations moves at least one value by more than 9e-4.
        ReadOnlySpan<float> expected =
        [
            -0.174476899f, -0.205980389f, 0.259637108f, 0.078033823f, 0.041841853f,
            -0.174864063f, -0.206165996f, 0.259507534f, 0.078050856f, 0.043007525f,
            -0.175758759f, -0.207470962f, 0.257851039f, 0.078110269f, 0.046093878f,
            -0.175341963f, -0.206275208f, 0.258825933f, 0.077308730f, 0.046345339f
        ];
        using CpuBackend cpu = new();
        Dictionary<string, Tensor> weights = [];
        try
        {
            using FishAtdAudioEncoder encoder = new(new Qwen3AsrAudioConfig
            {
                NumMelBins = 8, DownsampleHiddenSize = 3, DModel = 8, Heads = 2, FfnDim = 12, Layers = 2,
                NWindow = 50, NWindowInfer = 800, OutputDim = 5
            });
            FishAudioFixture.Populate(encoder.ExpectedWeights(), weights);
            encoder.LoadWeights(weights);
            float[] mel = new float[8 * 300];
            FishAudioFixture.Fill("mel", mel);
            using Tensor output = encoder.Encode(cpu, mel);
            Assert.Equal(new TensorShape(1, 4, 5), output.Shape);
            ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>();
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0f, 1e-5f);
            }

            // The last three frames touch only the last convolution row. Earlier rows cannot see that change.
            for (int i = 0; i < mel.Length; i++)
            {
                if (i % 300 >= 297) mel[i] *= -3;
            }
            using Tensor changed = encoder.Encode(cpu, mel);
            ReadOnlySpan<float> after = changed.AsReadOnlySpan<float>();
            Assert.True(actual[..15].SequenceEqual(after[..15]));
            Assert.False(actual[15..].SequenceEqual(after[15..]));
        }
        finally
        {
            foreach (Tensor weight in weights.Values) weight.Dispose();
        }
    }

    [Fact]
    public void InvalidHistoryIsRejectedBeforeWeightAccess()
    {
        using CpuBackend cpu = new();
        using FishAtdAudioEncoder encoder = new();
        Assert.Throws<ArgumentException>(() => encoder.Encode(cpu, new float[128 * 299]));
        Assert.Throws<ArgumentException>(() => encoder.Encode(cpu, new float[128 * 301]));
    }
}
