namespace HartsyInference.Vision.VggtOmega;

/// <summary>What VGGT-Omega predicts for a scene of photos: each view's depth and confidence at the network's input size, its camera (world-to-camera <c>[R | t]</c>, OpenCV axes, and
/// pinhole intrinsics in pixels) and its camera token. The first view's camera is the scene's frame.</summary>
/// <param name="Views">Photos in the scene.</param>
/// <param name="Height">Rows of a map.</param>
/// <param name="Width">Columns of a map.</param>
/// <param name="Depth"><c>[views, height, width]</c>.</param>
/// <param name="Confidence"><c>[views, height, width]</c>, raw (<c>1 + exp</c>).</param>
/// <param name="WorldToCamera"><c>[views, 3, 4]</c> row-major.</param>
/// <param name="Intrinsics"><c>[views, 3, 3]</c> row-major, in pixels.</param>
/// <param name="CameraTokens"><c>[views, 2 * dim]</c>: the last tap's camera token of each view.</param>
public sealed record VggtOmegaPrediction(
    int Views, int Height, int Width, float[] Depth, float[] Confidence, float[] WorldToCamera, float[] Intrinsics, float[] CameraTokens);
