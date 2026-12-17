using HartsyInference.Audio.Models.Codecs.Dac;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Cuda;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Audio.Tests.VoiceIsolator;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Dac;

/// <summary>Semantic-DACVAE-Japanese-32dim (<c>weights.pth</c>, pinned 2ad9673b) against facebookresearch/dacvae (pinned 414c2078) run by
/// <c>tests/python-reference/irodori/dump_dacvae.py</c>: a four-second Japanese test clip (FLEURS, CC BY 4.0) resampled to 48 kHz, its posterior mean as Irodori-TTS
/// encodes it, and the decode with the watermark branch bypassed as Irodori-TTS decodes. Each stage starts from the reference's saved input, so an error is
/// attributed to the stage that made it. The second dump is 3.9 s, which is not a whole number of 1920-sample frames and so exercises the reflect pad.
///
/// <para><c>HARTSY_DACVAE_WEIGHTS</c> is the <c>weights.pth</c>; <c>HARTSY_DACVAE_REF</c> and <c>HARTSY_DACVAE_REF_PAD</c> are the two dumps.</para></summary>
public sealed class DacVaeParityTests(ITestOutputHelper output)
{
    // Measured 2026-12-16 on the CPU backend against the dumps (torch 2.6, float32, CPU); relative L2 error per stage.
    private const float EncoderBound = 2.5e-6f;   // measured 1.9e-6 (CPU, F32, Semantic-DACVAE-Japanese-32dim, a 4.0 s and a 3.9 s ja clip, 2026-12-16)
    private const float DecoderBound = 2.2e-6f;   // measured 1.65e-6
    // CUDA (cuDNN F32 convolutions on an RTX 3060, 2026-12-17): the same stages differ from the CPU numbers by 1e3 more, still far below anything audible.
    private const float CudaEncoderBound = 2.2e-3f;   // measured 1.81e-3 on a speech clip, 0.93e-3 on the synthetic one
    private const float CudaDecoderBound = 7.5e-4f;   // measured 6.14e-4

    [RealWeightsFact("HARTSY_DACVAE_WEIGHTS", "HARTSY_DACVAE_REF")]
    public void WholeFrames_MatchUpstream_OnCpu()
    {
        using CpuBackend backend = new();
        Run("HARTSY_DACVAE_REF", backend, "CPU", EncoderBound, DecoderBound);
    }

    [CudaRealWeightsFact("HARTSY_DACVAE_WEIGHTS", "HARTSY_DACVAE_REF")]
    public void WholeFrames_MatchUpstream_OnCuda()
    {
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        Run("HARTSY_DACVAE_REF", backend, "CUDA", CudaEncoderBound, CudaDecoderBound);
    }

    [RealWeightsFact("HARTSY_DACVAE_WEIGHTS", "HARTSY_DACVAE_REF_PAD")]
    public void ReflectPaddedTail_MatchesUpstream_OnCpu()
    {
        using CpuBackend backend = new();
        Run("HARTSY_DACVAE_REF_PAD", backend, "CPU", EncoderBound, DecoderBound);
    }

    [CudaRealWeightsFact("HARTSY_DACVAE_WEIGHTS", "HARTSY_DACVAE_REF_PAD")]
    public void ReflectPaddedTail_MatchesUpstream_OnCuda()
    {
        using CudaBackend backend = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        Run("HARTSY_DACVAE_REF_PAD", backend, "CUDA", CudaEncoderBound, CudaDecoderBound);
    }

    private void Run(string referenceVariable, IBackend backend, string device, float encoderBound, float decoderBound)
    {
        using PytorchPickleLoader pickle = new();
        pickle.Load(Environment.GetEnvironmentVariable("HARTSY_DACVAE_WEIGHTS")!);
        Dictionary<string, Tensor> weights = pickle.GetAllTensors();
        DacVae codec = new(DacVae.Semantic48kHz32Dim);
        codec.LoadWeights(weights);

        using SafeTensorsLoader dump = new();
        dump.Load(Environment.GetEnvironmentVariable(referenceVariable)!);
        Dictionary<string, Tensor> expected = dump.GetAllTensors();
        float[] input = Floats(expected["input"]);
        float[] latentMean = Floats(expected["latent_mean"]);
        float[] decoded = Floats(expected["decoded"]);
        Assert.Equal(48_000, (int)expected["sample_rate"].AsReadOnlySpan<int>()[0]);

        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        float[] latent = codec.Encode(backend, input, out int frames);
        double encodeSeconds = clock.Elapsed.TotalSeconds;
        Assert.Equal(codec.PaddedLength(input.Length) / 1920, frames);
        Assert.Equal(32 * frames, latent.Length);
        float encoderError = RelativeError(latent, latentMean);
        output.WriteLine($"{device} encode: {input.Length} samples -> {frames} frames, relative error {encoderError:E3}, max abs {MaxAbsError(latent, latentMean):E3}, {encodeSeconds:F2} s incl. first-use setup");
        Assert.True(encoderError <= encoderBound, $"encoder relative error {encoderError:E3} exceeds {encoderBound:E1}");

        // The decode starts from the reference's own latent, not ours.
        clock.Restart();
        float[] audio = codec.Decode(backend, latentMean, frames);
        double decodeSeconds = clock.Elapsed.TotalSeconds;
        Assert.Equal(decoded.Length, audio.Length);
        float decoderError = RelativeError(audio, decoded);
        output.WriteLine($"{device} decode: {audio.Length} samples, relative error {decoderError:E3}, max abs {MaxAbsError(audio, decoded):E3}, {decodeSeconds:F2} s");
        Assert.True(decoderError <= decoderBound, $"decoder relative error {decoderError:E3} exceeds {decoderBound:E1}");
    }

    private static float[] Floats(Tensor t) => t.AsReadOnlySpan<float>().ToArray();

    private static float RelativeError(float[] actual, float[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double difference = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            difference += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return (float)(Math.Sqrt(difference) / Math.Max(Math.Sqrt(norm), 1e-12));
    }

    private static float MaxAbsError(float[] actual, float[] expected)
    {
        float worst = 0f;
        for (int i = 0; i < expected.Length; i++) worst = MathF.Max(worst, MathF.Abs(actual[i] - expected[i]));
        return worst;
    }
}
