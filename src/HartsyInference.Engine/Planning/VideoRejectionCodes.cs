namespace HartsyInference.Engine.Planning;

/// <summary>Plan issue codes for rejected video artifacts.</summary>
internal static class VideoRejectionCodes
{
    /// <summary>The stored layout does not match any contract the engine reads.</summary>
    public const string IncompatibleLayout = "video.checkpoint.incompatible_layout";

    /// <summary>The build loads and decodes correctly but is known to generate unusable output.</summary>
    public const string UnusableBuild = "video.checkpoint.unusable_build";
}
