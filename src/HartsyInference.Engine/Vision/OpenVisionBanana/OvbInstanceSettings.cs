namespace HartsyInference.Engine.Vision.OpenVisionBanana;

/// <summary>The instance-segmentation post-processing parameters. The defaults are the release evaluator's winning settings
/// (<c>evaluation/instanceseg/inference_flux2_klein_instanceseg.py</c> L478-L482 and <c>postprocess.py</c> L35-L53 @ d457d3f),
/// not <c>decode.py</c>'s paper defaults (tau 14, gamma 5, theta_size 2e-4).</summary>
public sealed record OvbInstanceSettings
{
    /// <summary>The release's settings.</summary>
    public static OvbInstanceSettings Release { get; } = new();

    /// <summary>RGB distance below which a pixel is background, and the colour-bin width and merge distance.</summary>
    public double Tau { get; init; } = 58.0;

    /// <summary>A component smaller than this fraction of the image is noise.</summary>
    public double ThetaSize { get; init; } = 8e-4;

    /// <summary>A component keeping less than this fraction of its area after a 3x3 erosion is an edge artefact.</summary>
    public double ThetaErosion { get; init; } = 0.1;

    /// <summary>Same-colour fragments merge when their union box is at most this times the sum of their boxes.</summary>
    public double Gamma { get; init; } = 1.0;

    /// <summary>Snap the generated picture to black and the prompted colours before decoding.</summary>
    public bool Snapping { get; init; } = true;

    /// <summary>Give painted pixels the decoder left unassigned to the nearest instance.</summary>
    public bool GapFill { get; init; } = true;

    /// <summary>Gap-fill reach in pixels of the photo.</summary>
    public double GapFillRadius { get; init; } = 3.0;

    /// <summary>Minimum unsnapped RGB distance from black that counts as painted for the gap fill.</summary>
    public double GapFillThreshold { get; init; } = 58.0;

    /// <summary>Refine every instance with GrabCut on the photo.</summary>
    public bool GrabCut { get; init; } = true;

    /// <summary>GrabCut iterations.</summary>
    public int GrabCutIterations { get; init; } = 2;

    /// <summary>Erosion radius of the certain-foreground core (the fixed band).</summary>
    public int GrabCutRadius { get; init; } = 3;

    /// <summary>The outer probable-background ring is <c>max(1, round(radius * scale))</c> wide.</summary>
    public double GrabCutRingScale { get; init; } = 1.0;

    /// <summary>The crop around an instance is this times <c>max(radius, ring)</c> beyond its box.</summary>
    public int GrabCutCropMargin { get; init; } = 5;

    /// <summary>The refined mask replaces the input only when it keeps at least this fraction of its area.</summary>
    public double GrabCutMinAreaRatio { get; init; } = 0.9;
}
