namespace HartsyInference.Audio.Sampling;

/// <summary>A classifier-free-guidance scale fed to a model as a conditioning token instead of a second pass: the scale is
/// clamped to <c>[Min, Min + Step · (Bins − 1)]</c>, binned to the nearest multiple of <see cref="Step"/> above
/// <see cref="Min"/>, and shifted by <see cref="Offset"/> reserved ids.</summary>
/// <remarks>Float32 arithmetic with half-to-even rounding, as exported graphs bin it; a float64 binning can land one bin
/// apart at an exact half.</remarks>
/// <param name="Min">The scale of bin 0.</param>
/// <param name="Step">The scale between neighbouring bins.</param>
/// <param name="Bins">Bins in the vocabulary.</param>
/// <param name="Offset">Reserved ids before bin 0.</param>
public readonly record struct GuidanceScaleBins(double Min, double Step, int Bins, int Offset)
{
    /// <summary>Ids the channel holds: the reserved ids and every bin.</summary>
    public int Vocabulary => Offset + Bins;

    /// <summary>The scale bin <paramref name="bin"/> stands for.</summary>
    public double Scale(int bin) => Min + (Step * bin);

    /// <summary>The input id of guidance scale <paramref name="scale"/>.</summary>
    public int Token(float scale)
    {
        if (Bins < 1 || !(Step > 0) || Offset < 0)
            throw new InvalidOperationException($"Bins {Bins}, step {Step} and offset {Offset} make no vocabulary.");
        if (float.IsNaN(scale))
            throw new ArgumentOutOfRangeException(nameof(scale), scale, "A guidance scale is a number.");
        int maxBin = Bins - 1;
        float min = (float)Min;
        float clamped = Math.Clamp(scale, min, (float)Scale(maxBin));
        float bin = MathF.Round((clamped - min) / (float)Step, MidpointRounding.ToEven);
        return (int)Math.Clamp(bin, 0f, maxBin) + Offset;
    }
}
