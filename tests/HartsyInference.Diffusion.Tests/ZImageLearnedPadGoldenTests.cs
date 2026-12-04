using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Pins the Z-Image learned-padding path (the default) to exact outputs. The digests were recorded on the
/// unmodified transformer; any change to the learned route must reproduce them bit for bit. Lengths 16 image and 5
/// caption tokens are off a multiple of 32, so both pad paths run.</summary>
public sealed class ZImageLearnedPadGoldenTests
{
    // Recorded before the ZeroMasked / caption-stream change. Do not update to match a new output without a reason.
    private const string GoldenForward = "3CBB05E12BEDF16AE2ABC316A941195A5C24F3E2EB58FB37D09F022D7128B2B1";
    private const string GoldenPacked = "74E134DF91698C46886B2A95B3C85BA79E8DA32A5F55C05B665310A6C7E913F7";

    [Fact]
    public void LearnedPadPath_IsBitIdenticalToRecordedGolden()
    {
        using IBackend cpu = new CpuBackend();
        using ZImageTransformer transformer = new(ZImageTinyFixture.Config());
        transformer.LoadWeights(ZImageTinyFixture.Weights(seed: 7));

        Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 8, 8), seed: 11);
        Tensor caption = ZImageTinyFixture.Fill(new TensorShape(1, 5, ZImageTinyFixture.CapFeat), seed: 13);

        Tensor classic = transformer.Forward(cpu, latent, caption, sigma: 0.5f);
        string classicDigest = ZImageTinyFixture.Digest(classic);

        Tensor packedLatent = transformer.PatchifyLatent(cpu, latent);
        Tensor packed = transformer.ForwardPacked(cpu, packedLatent, caption, sigma: 0.5f, hPacked: 4, wPacked: 4);
        string packedDigest = ZImageTinyFixture.Digest(packed);

        Assert.True(GoldenForward == classicDigest, $"classic digest {classicDigest}; packed digest {packedDigest}");
        Assert.True(GoldenPacked == packedDigest, $"classic digest {classicDigest}; packed digest {packedDigest}");
    }
}
