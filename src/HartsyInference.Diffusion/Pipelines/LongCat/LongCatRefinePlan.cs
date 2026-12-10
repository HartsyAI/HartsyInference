namespace HartsyInference.Diffusion.Pipelines.LongCat;

/// <summary>The frame layout of one 720p refinement (<c>generate_refine</c>, meituan-longcat/LongCat-Video @ 58eb336). The
/// low-resolution clip's frames are resampled to <see cref="UpsampledFrames"/>, the first of them repeated
/// <see cref="FrontFrames"/> times in front and the last <see cref="BackFrames"/> times behind, so that the conditioning latents and
/// the noisy latents are each a multiple of four, the block-sparse attention's block. The refined clip is the decoded frames from
/// <see cref="FrontFrames"/> on, <see cref="UpsampledFrames"/> of them.</summary>
/// <param name="ConditionFrames">Conditioning frames after the front padding (0, or 13, 29, …), the count encoded for the condition.</param>
/// <param name="CondLatents">Leading latent frames that are conditioning.</param>
/// <param name="NoisyLatents">Latent frames that are denoised.</param>
public sealed record LongCatRefinePlan(int UpsampledFrames, int FrontFrames, int BackFrames, int ConditionFrames, int CondLatents,
    int NoisyLatents)
{
    /// <summary>The VAE's temporal downscale.</summary>
    private const int TemporalScale = 4;

    /// <summary>The latent frames of each group are a multiple of the block-sparse attention's temporal block.</summary>
    private const int Granularity = 4;

    /// <summary>Frames the VAE encodes: the padded clip.</summary>
    public int PaddedFrames => FrontFrames + UpsampledFrames + BackFrames;

    /// <summary>Latent frames of the padded clip.</summary>
    public int LatentFrames => CondLatents + NoisyLatents;

    /// <summary>The layout for a clip of <paramref name="clipFrames"/> frames whose first <paramref name="conditionFrames"/> frames
    /// (at the refined frame rate) are conditioning: 1 for image-to-video, 13 for a continuation, 0 for text-to-video. With
    /// <paramref name="spatialOnly"/> the frame count stays, else it doubles.</summary>
    public static LongCatRefinePlan For(int clipFrames, int conditionFrames, bool spatialOnly = false)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(clipFrames, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(conditionFrames);
        int upsampled = checked(spatialOnly ? clipFrames : 2 * clipFrames);
        if (conditionFrames >= upsampled)
            throw new ArgumentOutOfRangeException(nameof(conditionFrames), conditionFrames,
                $"A refinement conditions on fewer frames than the {upsampled} it produces.");
        int condLatents = 0, front = 0;
        if (conditionFrames > 0)
        {
            condLatents = RoundUp(1 + CeilingDivide(conditionFrames - 1, TemporalScale), Granularity);
            front = 1 + (condLatents - 1) * TemporalScale - conditionFrames;
        }
        // The noisy frames are counted before the front padding, as the reference counts them.
        int noisyFrames = upsampled - conditionFrames;
        int noisyLatents = RoundUp(CeilingDivide(noisyFrames, TemporalScale), Granularity);
        int back = noisyLatents * TemporalScale - noisyFrames;
        return new LongCatRefinePlan(upsampled, front, back, conditionFrames + front, condLatents, noisyLatents);
    }

    private static int CeilingDivide(int value, int divisor) => (value + divisor - 1) / divisor;

    private static int RoundUp(int value, int multiple) => CeilingDivide(value, multiple) * multiple;
}
