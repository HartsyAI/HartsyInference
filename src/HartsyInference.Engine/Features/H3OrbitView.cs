namespace HartsyInference.Engine.Features;

/// <summary>One frame of the orbit and the camera the prompt asks for at it. Azimuth 0 is the input view and grows as the camera
/// passes the subject's right side (90), back (180) and left side (270) back to the input view (360) on the last frame; elevation 0
/// is eye level. Nominal: these are the angles the prompt asks for, not cameras solved from the frames.</summary>
/// <param name="Frame">Zero-based frame index.</param>
/// <param name="AzimuthDegrees">Angle around the subject, 0 to 360.</param>
/// <param name="ElevationDegrees">Angle above eye level.</param>
public readonly record struct H3OrbitView(int Frame, double AzimuthDegrees, double ElevationDegrees);
