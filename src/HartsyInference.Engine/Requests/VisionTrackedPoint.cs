namespace HartsyInference.Engine.Requests;

/// <summary>One sparse point in an output frame. Pixel centres are at +0.5. An occluded point retains its estimate.</summary>
/// <param name="ObjectId">Object id of the input prompt.</param>
/// <param name="QueryIndex">Index in input order, flattening prompts and then their points.</param>
/// <param name="QueryFrame">Input frame on which the point was specified.</param>
/// <param name="X">Horizontal coordinate in source pixels, increasing to the right.</param>
/// <param name="Y">Vertical coordinate in source pixels, increasing downwards.</param>
/// <param name="Visibility">Probability that the point is visible.</param>
/// <param name="Confidence">Confidence in the estimated location.</param>
/// <param name="Motion">Probability that the point has moved in the world relative to its query frame.</param>
public readonly record struct VisionTrackedPoint(
    int ObjectId, int QueryIndex, int QueryFrame, float X, float Y, float Visibility, float Confidence, float Motion);
