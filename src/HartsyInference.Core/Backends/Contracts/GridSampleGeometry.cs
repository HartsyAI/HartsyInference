namespace HartsyInference.Core.Backends.Contracts;

/// <summary>The validated extents of one <see cref="IBackend.GridSample2D"/> call.</summary>
public readonly record struct GridSampleGeometry(int Batch, int Channels, int InputHeight, int InputWidth, int OutputHeight, int OutputWidth)
{
    /// <summary>Positions sampled per batch item.</summary>
    public long Samples => (long)OutputHeight * OutputWidth;

    /// <summary>Elements written.</summary>
    public long Total => (long)Batch * Channels * Samples;
}
