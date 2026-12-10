using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features;

/// <summary>What one orbit generation produced: the still both keyframes used, the generated frames, and the nominal camera of
/// every frame.</summary>
public sealed record H3SplatOrbitResult(ImageData Still, VideoGenerationResult Generated, IReadOnlyList<H3OrbitView> Cameras);
