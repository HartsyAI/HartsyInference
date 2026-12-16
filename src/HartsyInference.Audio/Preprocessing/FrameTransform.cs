namespace HartsyInference.Audio.Preprocessing;

/// <summary>An in-place complex transform of one size in both directions, through <see cref="FftPlan"/> where <see cref="Fft"/> would take its
/// slower general path and the size allows a plan.</summary>
/// <remarks>Two real signals fit in one transform as its real and imaginary part, and a real, symmetric gain can be applied to both without
/// taking them apart. Holds a work buffer: one instance for each worker.</remarks>
internal sealed class FrameTransform(int size)
{
    private readonly FftPlan? _plan = Fft.UsesBluestein(size) && FftPlan.IsSupported(size) ? new FftPlan(size) : null;

    /// <summary>Unscaled forward transform.</summary>
    public void Forward(Span<float> re, Span<float> im)
    {
        if (_plan is not null) _plan.Forward(re, im, re, im);
        else Fft.Transform(re, im, size);
    }

    /// <summary>Inverse of <see cref="Forward"/>, scaled by 1 over the size.</summary>
    public void Inverse(Span<float> re, Span<float> im)
    {
        // Swapping the two parts before and after turns the forward transform into the inverse one.
        Forward(im, re);
        float scale = 1f / size;
        for (int i = 0; i < size; i++)
        {
            re[i] *= scale;
            im[i] *= scale;
        }
    }
}
