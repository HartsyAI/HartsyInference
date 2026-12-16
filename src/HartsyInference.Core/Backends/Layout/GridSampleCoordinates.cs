namespace HartsyInference.Core.Backends.Layout;

/// <summary>What the numbers of a <see cref="IBackend.GridSample2D"/> grid mean on each axis of extent <c>size</c>.</summary>
public enum GridSampleCoordinates
{
    /// <summary>Pixel positions: 0 is the centre of the first pixel, <c>size − 1</c> of the last (deformable convolution, optical flow).</summary>
    Pixels,

    /// <summary>PyTorch <c>align_corners=True</c>: −1 and 1 are the centres of the first and last pixel.</summary>
    AlignCorners,

    /// <summary>PyTorch <c>align_corners=False</c>: −1 and 1 are the outer edges of the first and last pixel.</summary>
    HalfPixel,
}
