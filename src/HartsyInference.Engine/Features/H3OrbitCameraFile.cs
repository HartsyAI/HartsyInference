using System.Text.Json.Serialization;

namespace HartsyInference.Engine.Features;

/// <summary>The <c>cameras.json</c> document an orbit run writes.</summary>
internal sealed record H3OrbitCameraFile(string Preset, string Source, string Convention, int Width, int Height,
    IReadOnlyList<H3OrbitCameraEntry> Frames);

/// <summary>One frame of <see cref="H3OrbitCameraFile"/>: its RGBA file and nominal camera.</summary>
internal sealed record H3OrbitCameraEntry(int Index, string File, double AzimuthDeg, double ElevationDeg);

/// <summary>Source-generated serializer for <see cref="H3OrbitCameraFile"/>.</summary>
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower)]
[JsonSerializable(typeof(H3OrbitCameraFile))]
internal sealed partial class H3OrbitCameraJsonContext : JsonSerializerContext
{
}
