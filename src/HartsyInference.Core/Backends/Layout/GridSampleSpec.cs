namespace HartsyInference.Core.Backends.Layout;

/// <summary>How <see cref="IBackend.GridSample2D"/> reads its grid and its input's border.</summary>
public readonly record struct GridSampleSpec(GridSampleCoordinates Coordinates, GridSamplePadding Padding);
