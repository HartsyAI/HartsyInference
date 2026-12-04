using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Bailing;

/// <summary>The BailingMoeV2 <c>video_rope</c> positions of a text-to-image block and the rotary tables built from them, checked against a double-precision
/// transcription of upstream <c>get_t_scale_rope_index</c> and <c>apply_3d_rotary_pos_emb</c>.</summary>
[Trait("Category", "Rope")]
public sealed class BailingVideoRopeTests
{
    private const int L = 5;                 // real prompt-plus-template rows
    private const int Head = 128, Rotary = 64, Half = 32;
    private const double Theta = 600_000d;

    private static double InvFreq(int k) => Math.Pow(Theta, -(2.0 * k) / Rotary);

    [Fact]
    public void BlockPositionsFollowTheGridRule()
    {
        float[] p = BailingVideoRope.Positions(L, L + 258 + 2);
        ExpectTriple(p, 0, 0, 0, 0);
        ExpectTriple(p, L - 1, L - 1, L - 1, L - 1);
        ExpectTriple(p, L, L, L, L);                                   // start marker
        ExpectTriple(p, L + 1, L + 1, L + 1, L - 126);                 // query 0: width L+1+(0-127)
        ExpectTriple(p, L + 256, L + 1, L + 1, L - 126 + 255);         // query 255
        ExpectTriple(p, L + 257, L + 2, L + 2, L + 2);                 // end marker
        ExpectTriple(p, L + 258, L + 3, L + 3, L + 3);                 // trailing text continues from L+3
    }

    [Fact]
    public void TextRowsGetTheStandardSplitHalfPartialRotary()
    {
        MultimodalRope rope = BailingVideoRope.Tables(BailingVideoRope.Positions(L, L));
        ReadOnlySpan<float> c = rope.TextCos.AsSpan<float>(), s = rope.TextSin.AsSpan<float>();
        for (int r = 0; r < L; r++)
        {
            for (int k = 0; k < Half; k++)
            {
                double angle = r * InvFreq(k);
                AssertNear(Math.Cos(angle), c[r * Head + k]);
                AssertNear(Math.Cos(angle), c[r * Head + k + Half]);   // cat(freqs, freqs)
                AssertNear(Math.Sin(angle), s[r * Head + k]);
                AssertNear(Math.Sin(angle), s[r * Head + k + Half]);
            }
            for (int i = Rotary; i < Head; i++)
            {
                AssertNear(1.0, c[r * Head + i]);                    // unrotated tail of the head
                AssertNear(0.0, s[r * Head + i]);
            }
        }
    }

    [Fact]
    public void QueryRowsReadHeightAndWidthAcrossThePairsAndTheTimeAxisOnItsOwn()
    {
        const int rows = L + 258;
        float[] p = BailingVideoRope.Positions(L, rows);
        MultimodalRope rope = BailingVideoRope.Tables(p);
        ReadOnlySpan<float> c = rope.TextCos.AsSpan<float>(), s = rope.TextSin.AsSpan<float>();
        int row = L + 1 + 7;                              // query 7
        double t = L + 1, h = L + 1, w = L - 126 + 7;

        for (int k = 0; k < Half; k++)
        {
            double axis = PairAxis(k) switch { 0 => t, 1 => h, _ => w };
            double angle = axis * InvFreq(k);
            AssertNear(Math.Cos(angle), c[row * Head + k]);
            AssertNear(Math.Sin(angle), s[row * Head + k]);
        }
        // The pattern the spec names: pair 0 height, pair 1 width, pair 23 width, pair 24 temporal, pair 31 temporal.
        Assert.Equal(1, BailingVideoRope.PairAxis(0));
        Assert.Equal(2, BailingVideoRope.PairAxis(1));
        Assert.Equal(2, BailingVideoRope.PairAxis(23));
        Assert.Equal(0, BailingVideoRope.PairAxis(24));
        Assert.Equal(0, BailingVideoRope.PairAxis(31));
    }

    [Fact]
    public void EachPairSharesItsAxisAcrossBothHalvesAndTheTailIsIdentity()
    {
        MultimodalRope rope = BailingVideoRope.Tables(BailingVideoRope.Positions(L, L + 3));
        ReadOnlySpan<float> c = rope.TextCos.AsSpan<float>();
        for (int r = 0; r < L + 3; r++)
        {
            for (int k = 0; k < Half; k++) Assert.Equal(c[r * Head + k], c[r * Head + k + Half]);
            for (int i = Rotary; i < Head; i++) Assert.Equal(1f, c[r * Head + i]);
        }
    }

    [Fact]
    public void TablesRefuseAPartialTripleAnOddOrOversizedRotaryWidth()
    {
        Assert.Throws<ArgumentException>(() => BailingVideoRope.Tables(new float[4]));
        Assert.Throws<ArgumentException>(() => BailingVideoRope.Tables(new float[3], headDim: 16, rotaryDim: 17));   // odd width
        Assert.Throws<ArgumentException>(() => BailingVideoRope.Tables(new float[3], headDim: 16, rotaryDim: 32));   // wider than the head
    }

    private static int PairAxis(int k) => BailingVideoRope.PairAxis(k);



    private static void ExpectTriple(float[] p, int row, float t, float h, float w)
    {
        Assert.Equal(t, p[row * 3]);
        Assert.Equal(h, p[row * 3 + 1]);
        Assert.Equal(w, p[row * 3 + 2]);
    }

    private static void AssertNear(double expected, float actual) => Assert.True(Math.Abs(expected - actual) <= 1e-5, $"expected {expected}, got {actual}");
}
