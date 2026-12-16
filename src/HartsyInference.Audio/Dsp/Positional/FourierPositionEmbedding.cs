namespace HartsyInference.Audio.Dsp.Positional;

/// <summary>Parameter-free Fourier embedding of a point in space: per coordinate, <c>sin</c> then <c>cos</c> of
/// <c>2π · scale · coordinate · frequency</c> over a fixed frequency set, coordinates in order.</summary>
/// <remarks>Arithmetic is float32 in the order PyTorch evaluates <c>2·π·scale·x·f</c> (the scalar product first), so a ported
/// model sees the angles its checkpoint was trained on.</remarks>
public static class FourierPositionEmbedding
{
    /// <summary>The marker a padding channel carries instead of a position (every coordinate equal to it).</summary>
    public const float InvalidCoordinate = -0.1f;

    /// <summary>The width of the embedding of <paramref name="dims"/> coordinates over <paramref name="frequencyCount"/> frequencies.</summary>
    public static int Width(int dims, int frequencyCount) => 2 * dims * frequencyCount;

    /// <summary>Whether every coordinate equals <paramref name="value"/>.</summary>
    public static bool AllEqual(ReadOnlySpan<float> coordinates, float value)
    {
        foreach (float c in coordinates)
        {
            if (c != value)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>Writes the embedding of <paramref name="coordinates"/> into <paramref name="destination"/>
    /// (<see cref="Width"/> values); a width beyond that is zero-filled.</summary>
    public static void Embed(ReadOnlySpan<float> coordinates, ReadOnlySpan<float> frequencies, double coordinateScale, Span<float> destination)
    {
        int dims = coordinates.Length;
        int count = frequencies.Length;
        if (destination.Length < Width(dims, count))
        {
            throw new ArgumentException($"The destination needs {Width(dims, count)} values, got {destination.Length}.", nameof(destination));
        }
        float factor = (float)(2.0 * Math.PI * coordinateScale);
        destination.Clear();
        for (int d = 0; d < dims; d++)
        {
            int sinOffset = d * 2 * count;
            for (int f = 0; f < count; f++)
            {
                float angle = factor * coordinates[d] * frequencies[f];
                destination[sinOffset + f] = MathF.Sin(angle);
                destination[sinOffset + count + f] = MathF.Cos(angle);
            }
        }
    }
}
