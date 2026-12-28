using HartsyInference.Engine.Requests;

namespace HartsyInference.API.Endpoints;

/// <summary>The first text message of <c>/v1/native/live-music/ws</c>: which model to open, how the stream starts, and how the audio
/// travels.</summary>
public sealed class NativeLiveMusicOpenRequest
{
    /// <summary>Catalog id (<c>magenta-rt3</c>), local path, or HuggingFace repo id.</summary>
    public required string Model { get; set; }

    /// <summary>Explicit model folder; wins over catalog resolution. Must be an absolute path.</summary>
    public string? ModelPath { get; set; }

    /// <summary>The first style, seed, sampling and optional memory policy for the session.</summary>
    public LiveMusicRequest Request { get; set; } = new();

    /// <summary>Frames the server may run ahead of playback, 1 to 50. More absorbs slow frames; fewer makes a style change heard sooner.</summary>
    public int LeadFrames { get; set; } = 4;

    /// <summary>Audio encoding: <c>pcm16</c> (little-endian signed 16-bit, the default) or <c>f32</c> (little-endian 32-bit float).</summary>
    public string Format { get; set; } = "pcm16";
}
