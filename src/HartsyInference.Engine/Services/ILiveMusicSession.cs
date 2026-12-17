namespace HartsyInference.Engine.Services;

/// <summary>A live music stream on a loaded model, opened by <see cref="ILiveMusicService.OpenAsync"/>: each <see cref="Generate"/> call
/// makes the next frames of audio, and the style and sampling can change from any thread while it runs.</summary>
/// <remarks>
/// <list type="bullet">
/// <item><see cref="Generate"/> runs on one thread at a time and takes the device gate per call, so other services run between calls.</item>
/// <item>A change takes effect from the first frame that starts after it.</item>
/// <item>The model is pinned while the stream is open; an engine release closes the stream, which then reports
/// <see cref="ObjectDisposedException"/>.</item>
/// </list></remarks>
public interface ILiveMusicSession : IDisposable
{
    /// <summary>Sample rate of the audio, in Hz.</summary>
    int SampleRate { get; }

    /// <summary>Audio channels, interleaved.</summary>
    int Channels { get; }

    /// <summary>Samples per channel in one frame.</summary>
    int FrameSamples { get; }

    /// <summary>Frames made so far.</summary>
    long FramesGenerated { get; }

    /// <summary>Sets the style from text and returns the style tokens it became.</summary>
    IReadOnlyList<int> SetStyle(string prompt);

    /// <summary>Sets the style as the model's own style tokens, one per level, or null to mask the style.</summary>
    void SetStyleTokens(IReadOnlyList<int>? tokens);

    /// <summary>Sets the sampling temperature (zero is greedy) and the codes kept before each draw.</summary>
    void SetSampling(float temperature, int topK);

    /// <summary>Makes <paramref name="frames"/> frames into <paramref name="audio"/>: <c>frames · FrameSamples · Channels</c>
    /// interleaved samples in [-1, 1].</summary>
    void Generate(int frames, Span<float> audio);
}
