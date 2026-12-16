using System.Security.Cryptography;
using HartsyInference.Audio.Models.Codecs.Dac;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Dac;

/// <summary>The DAC encoder and decoder with the default key layout (descript's) give the same bytes as before <see cref="DacConfig.DecoderUnitBlockIndices"/> and
/// <see cref="DacConfig.DecoderFinalKeys"/> existed: the digests below were produced by the code of main at <c>b0183ef24</c> (before those two options) on the same tiny
/// random network, then checked against this code. Every user of the two classes (the public <c>Dac</c>, XCodec, the MiniMax Music 3 vocoder, the Spark-TTS BiCodec wave generator) builds its
/// config without either option, so they share this layout. Fish Audio's ModifiedDac has its own copy of the decoder and is untouched.</summary>
public sealed class DacDefaultLayoutGoldenTests(ITestOutputHelper output)
{
    private const string EncoderSha256 = "5344d1b7d796c3b5602485904c71d1556ca08291c15bcd7df59af96a7501b622";
    private const string DecoderSha256 = "27004e43f57232960e8ab374dd56ad4e44294204ec27d285d53c24d36f3b626e";

    [Fact]
    public void DefaultLayout_EncoderAndDecoder_KeepTheirBytes()
    {
        DacConfig cfg = new()
        {
            SampleRate = 1_600, EncoderDim = 4, DecoderDim = 16, EncoderRates = [2, 2], DecoderRates = [2, 2], CodebookDim = 3, TransposeWeightNormDim0 = true,
        };
        Dictionary<string, Tensor> w = TinyDacWeights.Weights(seed: 7);
        DacEncoder encoder = new(cfg, "encoder");
        encoder.LoadWeights(w);
        DacDecoder decoder = new(cfg, "decoder");
        decoder.LoadWeights(w);
        using CpuBackend backend = new();

        float[] pcm = TinyDacWeights.Wave(4 * 24);
        using Tensor input = new(new TensorShape(1, 1, pcm.Length), DType.F32);
        pcm.CopyTo(input.AsSpan<float>());
        using Tensor encoded = encoder.Forward(backend, input, 1, pcm.Length);
        string encoderDigest = Digest(encoded);
        // The decoder takes a latent of the decoder's input width: a fixed deterministic one.
        int latentDim = (int)cfg.LatentDim;
        using Tensor latent = new(new TensorShape(1, latentDim, 24), DType.F32);
        Span<float> l = latent.AsSpan<float>();
        for (int i = 0; i < l.Length; i++) l[i] = 0.4f * MathF.Sin(i * 0.11f);
        using Tensor decoded = decoder.Forward(backend, latent, 1, 24);
        string decoderDigest = Digest(decoded);
        output.WriteLine($"encoder {encoderDigest}\ndecoder {decoderDigest}");

        Assert.Equal(EncoderSha256, encoderDigest);
        Assert.Equal(DecoderSha256, decoderDigest);
    }

    private static string Digest(Tensor t) => Convert.ToHexString(SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(t.AsReadOnlySpan<float>()))).ToLowerInvariant();
}
