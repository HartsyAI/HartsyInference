using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.Vision.VggtOmega;

namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>The scene's points in the form Grog3D's flows read: the cube over the confident points of every view (in the first camera's frame), and those points packed per voxel of the
/// structure flow's 16³ lattice and of the geometry flow's 32³ lattice.</summary>
/// <param name="Cube">The padded cube the lattices cover; the sampled mesh lives in it, normalised to <c>[-0.5, 0.5]³</c>.</param>
/// <param name="Structure">Points per voxel of the structure lattice.</param>
/// <param name="Geometry">Points per voxel of the geometry lattice.</param>
/// <param name="ConfidentPoints">Pixels above the confidence threshold: the points the cube was fitted to.</param>
public sealed record Grog3DScenePoints(PaddedCube Cube, Grog3DPackedPoints Structure, Grog3DPackedPoints Geometry, int ConfidentPoints)
{
    /// <summary>The unprojected points the lattices were packed from, set by <see cref="Build"/>: the texture stage packs them again over the mesh's own cube.</summary>
    public Grog3DUnprojectedPoints? Unprojected { get; init; }

    /// <summary>Unprojects <paramref name="prediction"/> (depth and confidence rounded to half precision, as the training caches were), keeps the pixels above
    /// <see cref="Grog3DRelease.ConfidenceThreshold"/>, fits the cube and packs both lattices. Single cube, no gravity frame and no point filters: the release's default run.</summary>
    /// <param name="prediction">VGGT-Omega's output for the photos.</param>
    /// <param name="pixels"><c>[views, 3, height, width]</c> floats in <c>[0, 1]</c>: the colours of the points (the photos as VGGT-Omega read them).</param>
    /// <param name="cancellationToken">Stops the work.</param>
    /// <param name="shuffle">The order a crowded voxel's points are thinned in, per lattice (<see cref="Grog3DPointPacker.Pack"/>); null draws it from the engine's seeded generator. The
    /// release draws it from <c>torch.randperm</c>, so a comparison with upstream passes the permutations upstream drew.</param>
    /// <exception cref="ArgumentException">The pixels do not match the prediction, or no pixel is confident.</exception>
    public static Grog3DScenePoints Build(VggtOmegaPrediction prediction, ReadOnlySpan<float> pixels, CancellationToken cancellationToken = default, Func<int, int[]>? shuffle = null)
    {
        ArgumentNullException.ThrowIfNull(prediction);
        int views = prediction.Views, height = prediction.Height, width = prediction.Width;
        long count = (long)views * height * width;
        if (pixels.Length != count * 3)
        {
            throw new ArgumentException($"Expected {count * 3} pixel values for {views} views of {height}x{width}; got {pixels.Length}.", nameof(pixels));
        }

        (double[] points, float[] confidence) = DepthUnprojector.Unproject(
            prediction.Depth, prediction.Confidence, prediction.WorldToCamera, prediction.Intrinsics, views, height, width, Grog3DRelease.ConfidenceThreshold, roundToHalf: true);
        cancellationToken.ThrowIfCancellationRequested();
        PaddedCube cube;
        int confident;
        try
        {
            (cube, float[] kept) = PaddedCube.Fit(points, Grog3DRelease.CubePadding);
            confident = kept.Length / 3;
        }
        catch (ArgumentException exception)
        {
            throw new ArgumentException("No pixel of the photos is confident enough to place a scene: try photos with more overlap.", nameof(prediction), exception);
        }

        // channel-first photos to the points' pixel order: [view, y, x, rgb]
        float[] rgb = new float[count * 3];
        int plane = height * width;
        for (int v = 0; v < views; v++)
        {
            for (int i = 0; i < plane; i++)
            {
                for (int c = 0; c < 3; c++)
                {
                    rgb[((long)v * plane + i) * 3 + c] = pixels[(int)(((long)v * 3 + c) * plane + i)];
                }
            }
        }

        Grog3DPackedPoints structure = Grog3DPointPacker.Pack(points, confidence, rgb, cube, Grog3DRelease.StructureResolution, shuffle: shuffle, cancellationToken: cancellationToken);
        Grog3DPackedPoints geometry = Grog3DPointPacker.Pack(points, confidence, rgb, cube, Grog3DRelease.GeometryResolution, shuffle: shuffle, cancellationToken: cancellationToken);
        return new Grog3DScenePoints(cube, structure, geometry, confident) { Unprojected = new Grog3DUnprojectedPoints(points, confidence, rgb) };
    }
}
