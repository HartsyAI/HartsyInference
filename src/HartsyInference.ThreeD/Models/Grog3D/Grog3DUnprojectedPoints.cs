namespace HartsyInference.ThreeD.Models.Grog3D;

/// <summary>Every pixel of every view as a scene point, in the order the packer reads them: <see cref="Points"/> (<c>[N, 3]</c>, NaN where the pixel is not confident), the raw
/// <see cref="Confidence"/> (<c>[N]</c>) and the pixel colours <see cref="Rgb"/> (<c>[N, 3]</c> in <c>[0, 1]</c>).</summary>
public sealed record Grog3DUnprojectedPoints(double[] Points, float[] Confidence, float[] Rgb);
