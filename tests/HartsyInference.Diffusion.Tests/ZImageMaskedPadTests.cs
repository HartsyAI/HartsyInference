using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The ZeroMasked (Ming-Image) padding route and the optional second caption stream on the tiny Z-Image DiT.
/// Base geometry: an 8×8 latent gives 16 image tokens (padded to 32), and a 40-token caption pads to 64, so the pad hook can
/// tell the image pad (32) from the caption pad (64) by length.</summary>
public sealed class ZImageMaskedPadTests
{
    private const int ImagePadded = 32;
    private const int CaptionPadded = 64;

    private static Tensor Latent8() => ZImageTinyFixture.Fill(new TensorShape(1, 16, 8, 8), seed: 11);
    private static Tensor Caption40() => ZImageTinyFixture.Fill(new TensorShape(1, 40, ZImageTinyFixture.CapFeat), seed: 13);

    private static ZImageTransformer Make(ZImagePadStrategy strategy, Dictionary<string, Tensor>? weights = null, Action<Tensor, int, int>? hook = null)
    {
        ZImageTransformer t = new(ZImageTinyFixture.Config() with { PadStrategy = strategy });
        t.LoadWeights(weights ?? ZImageTinyFixture.Weights(seed: 7));
        t.PadFillHook = hook;
        return t;
    }

    /// <summary>Writes finite garbage into every pad row [realLen, paddedLen) of a padded [B, paddedLen, hidden] tensor.</summary>
    private static void Scribble(Tensor t, int realLen, int paddedLen)
    {
        int hidden = (int)t.Shape[2];
        int batch = (int)t.Shape[0];
        Span<float> s = t.AsSpan<float>();
        Random rng = new(99);
        for (int b = 0; b < batch; b++)
            for (int row = realLen; row < paddedLen; row++)
                for (int d = 0; d < hidden; d++)
                    s[(b * paddedLen + row) * hidden + d] = ((float)rng.NextDouble() * 2f - 1f) * 1000f;
    }

    /// <summary>Scribbles the pad rows of the tensors whose padded length is selected (image 32, caption 64 in this file).</summary>
    private static Action<Tensor, int, int> Garbage(bool image, bool caption) => (t, realLen, paddedLen) =>
    {
        bool selected = (paddedLen == ImagePadded && image) || (paddedLen == CaptionPadded && caption);
        if (selected) Scribble(t, realLen, paddedLen);
    };

    private static (string Classic, string Packed) Digests(ZImageTransformer t, Tensor latent, Tensor caption, Tensor? extra = null)
    {
        using IBackend cpu = new CpuBackend();
        string classic = ZImageTinyFixture.Digest(t.Forward(cpu, latent, caption, sigma: 0.5f, captionExtra: extra));
        Tensor packedLatent = t.PatchifyLatent(cpu, latent);
        int hPacked = (int)latent.Shape[2] / 2, wPacked = (int)latent.Shape[3] / 2;
        string packed = ZImageTinyFixture.Digest(t.ForwardPacked(cpu, packedLatent, caption, sigma: 0.5f, hPacked: hPacked, wPacked: wPacked, captionExtra: extra));
        return (classic, packed);
    }

    [Fact]
    public void ZeroMasked_PadContents_CannotChangeAnyValidToken()
    {
        (string Classic, string Packed) clean = Digests(Make(ZImagePadStrategy.ZeroMasked), Latent8(), Caption40());
        (string Classic, string Packed) imageGarbage = Digests(Make(ZImagePadStrategy.ZeroMasked, hook: Garbage(image: true, caption: false)), Latent8(), Caption40());
        (string Classic, string Packed) captionGarbage = Digests(Make(ZImagePadStrategy.ZeroMasked, hook: Garbage(image: false, caption: true)), Latent8(), Caption40());
        (string Classic, string Packed) bothGarbage = Digests(Make(ZImagePadStrategy.ZeroMasked, hook: Garbage(image: true, caption: true)), Latent8(), Caption40());

        Assert.Equal(clean, imageGarbage);
        Assert.Equal(clean, captionGarbage);
        Assert.Equal(clean, bothGarbage);
    }

    [Fact]
    public void ZeroMasked_LearnedPadTokens_AreNotRead()
    {
        Dictionary<string, Tensor> weights = ZImageTinyFixture.Weights(seed: 7);
        Dictionary<string, Tensor> garbagePadTokens = ZImageTinyFixture.Weights(seed: 7);
        garbagePadTokens["cap_pad_token"] = ZImageTinyFixture.Fill(new TensorShape(1, ZImageTinyFixture.Hidden), seed: 5, scale: 1000f);
        garbagePadTokens["x_pad_token"] = ZImageTinyFixture.Fill(new TensorShape(1, ZImageTinyFixture.Hidden), seed: 6, scale: 1000f);

        (string Classic, string Packed) a = Digests(Make(ZImagePadStrategy.ZeroMasked, weights), Latent8(), Caption40());
        (string Classic, string Packed) b = Digests(Make(ZImagePadStrategy.ZeroMasked, garbagePadTokens), Latent8(), Caption40());

        Assert.Equal(a, b);
    }

    [Fact]
    public void ZeroMasked_WithoutPadding_MatchesLearned()
    {
        // 16×16 latent → 64 image tokens and a 32-token caption: both already multiples of 32, so no key bias exists and the
        // two routes must agree exactly.
        Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 16, 16), seed: 21);
        Tensor caption = ZImageTinyFixture.Fill(new TensorShape(1, 32, ZImageTinyFixture.CapFeat), seed: 23);

        Assert.Equal(
            Digests(Make(ZImagePadStrategy.Learned), latent, caption),
            Digests(Make(ZImagePadStrategy.ZeroMasked), latent, caption));
    }

    [Fact]
    public void ZeroMasked_WithPadding_DiffersFromLearned()
    {
        // Sanity that the route is actually engaged: the padded configuration must not coincide with the learned route.
        Assert.NotEqual(
            Digests(Make(ZImagePadStrategy.Learned), Latent8(), Caption40()),
            Digests(Make(ZImagePadStrategy.ZeroMasked), Latent8(), Caption40()));
    }

    [Fact]
    public void CaptionExtra_ChangesTheOutput()
    {
        Tensor extra = ZImageTinyFixture.Fill(new TensorShape(1, 3, ZImageTinyFixture.Hidden), seed: 31);
        Assert.NotEqual(
            Digests(Make(ZImagePadStrategy.Learned), Latent8(), Caption40()),
            Digests(Make(ZImagePadStrategy.Learned), Latent8(), Caption40(), extra));
    }

    [Fact]
    public void CaptionExtra_PadSlots_AreMasked()
    {
        // 16×16 latent: 64 image tokens, no image pad. Caption 5 + extra 3 = 8 combined rows, padded to 32, so the pad hook
        // fires on the combined caption tensor with realLen 8 and paddedLen 32: rows 8..31 are the second-stream pad slots.
        Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 16, 16), seed: 41);
        Tensor caption = ZImageTinyFixture.Fill(new TensorShape(1, 5, ZImageTinyFixture.CapFeat), seed: 43);
        Tensor extra = ZImageTinyFixture.Fill(new TensorShape(1, 3, ZImageTinyFixture.Hidden), seed: 47);

        (string Classic, string Packed) clean = Digests(Make(ZImagePadStrategy.ZeroMasked), latent, caption, extra);

        int fired = 0;
        (string Classic, string Packed) garbage = Digests(
            Make(ZImagePadStrategy.ZeroMasked, hook: (t, real, padded) =>
            {
                if (padded != 32 || real != 8) return;
                fired++;
                Scribble(t, real, padded);
            }),
            latent, caption, extra);

        Assert.True(fired > 0, "The pad hook never saw the combined caption pad; the test would pass vacuously.");
        Assert.Equal(clean, garbage);
    }

    [Fact]
    public void CaptionExtra_RefinedCacheIsKeyedOnTheSecondStream()
    {
        Tensor caption = ZImageTinyFixture.Fill(new TensorShape(1, 5, ZImageTinyFixture.CapFeat), seed: 53);
        Tensor extraA = ZImageTinyFixture.Fill(new TensorShape(1, 3, ZImageTinyFixture.Hidden), seed: 55);
        Tensor extraB = ZImageTinyFixture.Fill(new TensorShape(1, 3, ZImageTinyFixture.Hidden), seed: 57);
        using IBackend cpu = new CpuBackend();
        Tensor latent = ZImageTinyFixture.Fill(new TensorShape(1, 16, 8, 8), seed: 59);

        using ZImageTransformer warm = Make(ZImagePadStrategy.Learned);
        Tensor packed = warm.PatchifyLatent(cpu, latent);
        _ = warm.ForwardPacked(cpu, packed, caption, sigma: 0.5f, hPacked: 4, wPacked: 4, captionExtra: extraA);
        string afterSwap = ZImageTinyFixture.Digest(warm.ForwardPacked(cpu, packed, caption, sigma: 0.5f, hPacked: 4, wPacked: 4, captionExtra: extraB));

        using ZImageTransformer fresh = Make(ZImagePadStrategy.Learned);
        string expected = ZImageTinyFixture.Digest(fresh.ForwardPacked(cpu, packed, caption, sigma: 0.5f, hPacked: 4, wPacked: 4, captionExtra: extraB));

        Assert.Equal(expected, afterSwap);
    }

    [Fact]
    public void CaptionExtra_WrongWidth_IsRefused()
    {
        using IBackend cpu = new CpuBackend();
        using ZImageTransformer t = Make(ZImagePadStrategy.Learned);
        Tensor wrong = ZImageTinyFixture.Fill(new TensorShape(1, 3, 32), seed: 61);
        Assert.Throws<ArgumentException>(() => t.Forward(cpu, Latent8(), Caption40(), sigma: 0.5f, captionExtra: wrong));
    }
}
