namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>How far <see cref="HissReducer"/> goes.</summary>
/// <param name="DepthDb">The most it takes away.</param>
/// <param name="KeepAboveDb">How far a sound must stand over the estimated noise to stay whole. Sounds within <see cref="FullBelowDb"/> of the
/// noise get the full depth.</param>
/// <param name="QuietFromDb">How far a moment must lie under the loud parts of its band before anything happens.</param>
/// <param name="QuietFullDb">How far under them the full depth is allowed.</param>
/// <param name="SmoothFrames">Frames the gain is averaged over, an odd number, against musical noise.</param>
internal sealed record HissReduction(double DepthDb, double KeepAboveDb, double QuietFromDb, double QuietFullDb, int SmoothFrames)
{
    /// <summary>Distance to the noise up to which a sound gets the full depth.</summary>
    public const double FullBelowDb = 3;

    /// <summary>Up to 6 dB.</summary>
    public static HissReduction Light { get; } = new(6, 10, 8, 20, 7);

    /// <summary>Up to 10 dB.</summary>
    public static HissReduction Strong { get; } = new(10, 11, 8, 18, 9);
}
