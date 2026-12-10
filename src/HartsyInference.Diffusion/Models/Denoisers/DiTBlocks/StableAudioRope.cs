using HartsyInference.Core.Backends;
using HartsyInference.Core.Rope;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>Stable Audio's partial split-half (NeoX) RoPE — verified against <c>stable_audio_tools</c>'s
/// <c>RotaryEmbedding</c>/<c>apply_rotary_pos_emb</c>: only the leading <c>rotDim</c> channels of each
/// <c>headDim</c>-sized head rotate (GPT-J-style partial rotary, <c>rotDim &lt; headDim</c>); the remaining
/// channels pass through unchanged. Within the rotated span, pairing is split-half (index <c>d</c> with
/// <c>d + rotDim/2</c>), NOT interleaved adjacent pairs. Self-attention only — Stable Audio's cross-attention
/// never receives <c>rotary_pos_emb</c>.
///
/// <para>Applied via <c>RotaryCall.TokenMajor</c>, before the head permute, from rotate-half rows whose trailing
/// <c>[rotDim, headDim)</c> channels are never read. The rows live in a <see cref="RopeTableCache"/>: every attention of every
/// step reads the same two tables, and a host tensor would be uploaded again for each read.</para></summary>
public sealed class StableAudioRope : IDisposable
{
    private readonly RopeTableCache _tables;

    /// <param name="invFreq">The checkpoint's <c>transformer.rotary_pos_emb.inv_freq</c>, used as shipped, not recomputed from theta.</param>
    public StableAudioRope(float[] invFreq, int headDim)
    {
        ArgumentNullException.ThrowIfNull(invFreq);
        if (invFreq.Length == 0 || 2 * invFreq.Length > headDim)
            throw new ArgumentOutOfRangeException(nameof(invFreq), invFreq.Length, "Stable Audio RoPE rotates 2 × invFreq.Length channels, which must fit in headDim.");
        // The plan only carries the head width: the host writer below supplies every pair from the checkpoint's frequencies.
        RopeFrequencyPlan plan = RopeFrequencyPlan.Create(new RopeSpec { AxisDims = [headDim], Theta = 10_000.0 });
        RopeTableSettings settings = new()
        {
            AngleOrder = RopeAngleOrder.MultiplyByInverse, Layout = RopeTableLayout.RotateHalf, RotaryDim = 2 * invFreq.Length,
            Padding = RopeTablePadding.Zero, Preload = true, RetainedSignatures = 1,
        };
        _tables = new RopeTableCache(plan, settings, hostWriter: (positions, tokens, cos, sin) => WriteHostPairs(invFreq, positions, tokens, cos, sin));
    }

    /// <summary>The <c>[tokens, headDim]</c> rows for positions 0 to <paramref name="tokens"/> − 1; position 0 is the prepended global
    /// token. Hold the lease while the blocks read them.</summary>
    internal RopeTableLease Acquire(IBackend backend, int tokens)
    {
        float[] positions = new float[tokens];
        for (int i = 0; i < tokens; i++)
            positions[i] = i;
        return _tables.Acquire(backend, 0, tokens, positions);
    }

    /// <inheritdoc/>
    public void Dispose() => _tables.Dispose();

    /// <summary>Checkpoint frequencies in F32: <c>angle = position × invFreq[i]</c>, then <c>cos</c> and <c>sin</c> in F32.
    /// Positions are the sequence index, exact as floats.</summary>
    private static void WriteHostPairs(float[] invFreq, ReadOnlySpan<float> positions, int tokens, Span<float> cos, Span<float> sin)
    {
        int half = invFreq.Length;
        for (int t = 0; t < tokens; t++)
        {
            int row = t * half;
            for (int i = 0; i < half; i++)
            {
                float angle = positions[t] * invFreq[i];
                cos[row + i] = MathF.Cos(angle);
                sin[row + i] = MathF.Sin(angle);
            }
        }
    }
}
