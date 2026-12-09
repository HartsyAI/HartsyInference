using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features;

/// <summary>What one orbit run produced: the still both keyframes used, the generated frames, one 8-bit matte per frame, and the
/// nominal camera of every frame.</summary>
public sealed record H3SplatOrbitResult(ImageData Still, VideoGenerationResult Generated, IReadOnlyList<byte[]> Alphas,
    IReadOnlyList<H3OrbitView> Cameras);
