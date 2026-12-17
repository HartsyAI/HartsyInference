namespace HartsyInference.Diffusion.Streaming;

/// <summary>The pinhole camera of one frame: a row-major 4x4 rigid world-to-camera matrix, and the focal lengths and principal point as
/// fractions of the picture's width and height (0.5 is the centre).</summary>
public sealed record FrameCamera
{
    /// <summary>Creates a camera; the matrix is copied.</summary>
    /// <exception cref="ArgumentException">The matrix is not 16 finite values, or a focal length is not positive.</exception>
    public FrameCamera(ReadOnlySpan<float> worldToCamera, float focalX, float focalY, float centreX = 0.5f, float centreY = 0.5f)
    {
        if (worldToCamera.Length != 16)
            throw new ArgumentException($"A camera matrix holds 16 values; got {worldToCamera.Length}.", nameof(worldToCamera));
        foreach (float value in worldToCamera)
            if (!float.IsFinite(value))
                throw new ArgumentException("A camera matrix holds finite values.", nameof(worldToCamera));
        if (!(focalX > 0) || !(focalY > 0) || !float.IsFinite(focalX) || !float.IsFinite(focalY) || !float.IsFinite(centreX) || !float.IsFinite(centreY))
            throw new ArgumentException($"The focal lengths must be positive and the centre finite; got {focalX}, {focalY}, {centreX}, {centreY}.", nameof(focalX));
        WorldToCamera = worldToCamera.ToArray();
        (FocalX, FocalY, CentreX, CentreY) = (focalX, focalY, centreX, centreY);
    }

    /// <summary>The row-major world-to-camera matrix.</summary>
    public ReadOnlyMemory<float> WorldToCamera { get; }

    /// <summary>Focal length over the picture's width.</summary>
    public float FocalX { get; }

    /// <summary>Focal length over the picture's height.</summary>
    public float FocalY { get; }

    /// <summary>Principal point over the picture's width.</summary>
    public float CentreX { get; }

    /// <summary>Principal point over the picture's height.</summary>
    public float CentreY { get; }
}
