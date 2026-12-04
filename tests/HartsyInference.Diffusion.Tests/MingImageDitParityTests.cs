using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using static HartsyInference.Diffusion.Tests.MingImageFixture;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Tiny Ming-Image DiT parity against the fixture reference (<c>Fixtures/Ming</c>).
/// <para>Acceptance, written before the first run: relative L2 ≤ 1e-3 and max absolute error ≤ 5e-3 on the 1×16×8×12 output.
/// The weights are the fixture's BF16 tensors, read as the engine reads them, so no F32 re-rounding is involved.</para>
/// <para>Geometry: 4×6 packed image tokens (24, padded to 32) and a 256-row caption stream plus a directvlm stream of L rows.
/// L=20 gives 276 caption rows (padded to 288); L=32 gives 288 (no caption pad). Both run the ZeroMasked route.</para></summary>
public sealed class MingImageDitParityTests
{
    private const double RelL2Tolerance = 1e-3;
    private const float MaxAbsTolerance = 5e-3f;

    [Theory]
    [InlineData(20)]
    [InlineData(32)]
    public void ZeroMaskedDit_MatchesFixtureReference_ForBothCaptionStreamLengths(int l)
    {
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = new();
        loader.Load(Path("dit.safetensors"));
        using ZImageTransformer transformer = new(Config());
        transformer.LoadWeights(EngineWeights(loader));

        Tensor x = Npy($"dit_L{l}_x.npy");               // [16, 1, 8, 12] = C, F, H, W with F = 1
        Tensor cap = Npy($"dit_L{l}_cap_feats.npy");     // [256, 48] primary stream
        Tensor cap2 = Npy($"dit_L{l}_cap_feats_2.npy"); // [L, 64] directvlm stream at the DiT width
        Tensor expected = Npy($"dit_L{l}_out.npy");      // [16, 1, 8, 12]
        float sigma = Npy("dit_t.npy").AsSpan<float>()[0];

        Tensor latent = new(new TensorShape(1, 16, 8, 12), DType.F32);
        x.AsSpan<float>().CopyTo(latent.AsSpan<float>());
        Tensor caption = new(new TensorShape(1, 256, 48), DType.F32);
        cap.AsSpan<float>().CopyTo(caption.AsSpan<float>());
        Tensor extra = new(new TensorShape(1, l, 64), DType.F32);
        cap2.AsSpan<float>().CopyTo(extra.AsSpan<float>());

        Tensor classic = transformer.Forward(cpu, latent, caption, sigma, captionExtra: extra);
        (float maxAbs, double relL2) = Compare(classic, expected);

        Tensor packedLatent = transformer.PatchifyLatent(cpu, latent);
        Tensor packedOut = transformer.ForwardPacked(cpu, packedLatent, caption, sigma, hPacked: 4, wPacked: 6, captionExtra: extra);
        Tensor unpacked = transformer.UnpatchifyPacked(packedOut, 16, 4, 6);
        (float packedMaxAbs, double packedRelL2) = Compare(unpacked, expected);

        Assert.True(relL2 <= RelL2Tolerance && maxAbs <= MaxAbsTolerance,
            $"L={l} classic: relL2 {relL2:E3}, maxAbs {maxAbs:E3}");
        Assert.True(packedRelL2 <= RelL2Tolerance && packedMaxAbs <= MaxAbsTolerance,
            $"L={l} packed: relL2 {packedRelL2:E3}, maxAbs {packedMaxAbs:E3}");
    }
}
