using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>BailingMoeV2 <c>video_rope</c> positions and rotary tables for a text-to-image prompt, as <see cref="MultimodalRope"/> tables.</summary>
/// <remarks><para>Upstream <c>get_t_scale_rope_index</c> (scale factor 2.0) gives every row a (t, h, w) triple. Text row <c>i</c> is <c>(i, i, i)</c>. The
/// 256 query rows form a 1×256 grid, not 16×16: with <c>L</c> real rows before the block, the start marker is at <c>(L, L, L)</c>, query <c>j</c> is at
/// <c>(L+1, L+1, L−126+j)</c>, the end marker at <c>(L+2, L+2, L+2)</c>, and the text after it continues from <c>L+3</c>.</para>
/// <para>Rotary pairs: <c>apply_3d_rotary_pos_emb</c> with <c>video_rope</c> and <c>mrope_section</c> [8, 12, 12] reverses its interleaved list to
/// [24, 8, 24, 8] over the 64 rotary entries. Pairs 0–23 read height on even pairs and width on odd pairs; pairs 24–31 read temporal. The entries
/// <c>k</c> and <c>k+32</c> of one pair share its axis, which is the split-half pairing of <c>rotate_half</c>. Entries 64–127 of the head are not
/// rotated (cos 1, sin 0).</para></remarks>
public static class BailingVideoRope
{
    /// <summary>Query rows of a text-to-image block.</summary>
    public const int QueryRows = 256;

    /// <summary>Rotary width of the text encoder (<c>partial_rotary_factor</c> 0.5 of head dim 128).</summary>
    public const int RotaryDim = 64;

    private const int IndexPeriod = 32;               // the section pattern repeats every 32 rotary indices (pairs k and k+32 share an axis)
    private const int HeightWidthIndices = 24;        // indices 0–23 of each period interleave height and width

    /// <summary>Position axes: temporal, height and width, in that order.</summary>
    public const int Axes = 3;

    /// <summary>The axis (0 temporal, 1 height, 2 width) that frequency pair <paramref name="k"/> reads. Upstream's sections [24, 8, 24, 8] repeat over
    /// the rotary indices, so pair <c>k</c> takes index <c>k mod 32</c>: below 24 it alternates height (even) and width (odd), from 24 it is temporal.
    /// For a shorter rotary width (a tiny config) the same rule applies: the sections are absolute, so only the first pairs are read.</summary>
    public static int PairAxis(int k)
    {
        if (k < 0) throw new ArgumentOutOfRangeException(nameof(k), k, "A frequency pair index is not negative.");
        int index = k % IndexPeriod;
        if (index >= HeightWidthIndices) return 0;
        return index % 2 == 0 ? 1 : 2;
    }

    /// <summary>The (t, h, w) triples of a text-to-image sequence: <paramref name="realLength"/> real rows, then the start marker, the 256 query rows and the
    /// end marker, then trailing text. Returns <c>rows × 3</c> values, token-major.</summary>
    public static float[] Positions(int realLength, int rows)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(realLength);
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        float[] p = new float[rows * Axes];
        int L = realLength;
        for (int r = 0; r < rows; r++)
        {
            float t, h, w;
            if (r < L)
            {
                t = h = w = r;                                   // text
            }
            else if (r == L)
            {
                t = h = w = L;                                   // start marker
            }
            else if (r <= L + QueryRows)
            {
                int j = r - L - 1;
                t = h = L + 1;                                   // one grid row: height offset 0
                w = L - 126 + j;                                 // width offset j − 127 from L + 1
            }
            else if (r == L + QueryRows + 1)
            {
                t = h = w = L + 2;                               // end marker
            }
            else
            {
                t = h = w = r - (QueryRows - 1);                 // trailing text continues from L + 3
            }
            p[r * Axes] = t;
            p[r * Axes + 1] = h;
            p[r * Axes + 2] = w;
        }
        return p;
    }

    /// <summary>cos and sin tables <c>[1, tokens, headDim]</c> for token-major (t, h, w) <paramref name="positions"/>, as the text decoder's
    /// <see cref="MultimodalRope"/>. Rotary entries follow the axis of their pair; the rest of the head is the identity rotation.</summary>
    /// <exception cref="ArgumentException">The positions are not whole (t, h, w) triples, or the rotary width is not the encoder's.</exception>
    public static MultimodalRope Tables(ReadOnlySpan<float> positions, int headDim = 128, int rotaryDim = RotaryDim, double theta = 600_000d)
    {
        if (rotaryDim <= 0 || rotaryDim % 2 != 0 || headDim < rotaryDim)
            throw new ArgumentException($"The rotary width {rotaryDim} must be an even width no wider than the head dimension {headDim}.", nameof(rotaryDim));
        if (positions.Length % Axes != 0)
            throw new ArgumentException("Positions must be (t, h, w) triples.", nameof(positions));
        int tokens = positions.Length / Axes;
        int pairs = rotaryDim / 2;

        double[] invFreq = new double[pairs];
        for (int k = 0; k < pairs; k++) invFreq[k] = Math.Pow(theta, -(2.0 * k) / rotaryDim);

        Tensor cos = new(new TensorShape(1, tokens, headDim), DType.F32);
        Tensor sin = new(new TensorShape(1, tokens, headDim), DType.F32);
        Span<float> c = cos.AsSpan<float>(), s = sin.AsSpan<float>();
        for (int r = 0; r < tokens; r++)
        {
            int row = r * headDim;
            for (int k = 0; k < pairs; k++)
            {
                double angle = positions[r * Axes + PairAxis(k)] * invFreq[k];
                float cv = (float)Math.Cos(angle), sv = (float)Math.Sin(angle);
                c[row + k] = cv;
                c[row + k + pairs] = cv;
                s[row + k] = sv;
                s[row + k + pairs] = sv;
            }
            for (int i = rotaryDim; i < headDim; i++)
            {
                c[row + i] = 1f;
                s[row + i] = 0f;
            }
        }
        return new MultimodalRope(cos, sin, null, null, null);
    }
}
