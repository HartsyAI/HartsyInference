using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary>One Magenta RT 3 stream as an <see cref="ILiveMusicSession"/>: frames from <see cref="MagentaRtSession"/>, text styles through
/// the runner's MusicCoCa.</summary>
internal sealed class MagentaRtLiveMusicSession(MagentaRtLiveMusicRunner runner, MagentaRtSession session) : ILiveMusicSession
{
    /// <inheritdoc/>
    public int SampleRate => session.SampleRate;

    /// <inheritdoc/>
    public int Channels => session.Channels;

    /// <inheritdoc/>
    public int FrameSamples => session.FrameSamples;

    /// <inheritdoc/>
    public long FramesGenerated => session.FramesGenerated;

    /// <inheritdoc/>
    public IReadOnlyList<int> SetStyle(string prompt)
    {
        int[] tokens = runner.StyleTokens(prompt);
        session.SetStyle(tokens);
        return tokens;
    }

    /// <inheritdoc/>
    public void SetStyleTokens(IReadOnlyList<int>? tokens) => session.SetStyle(tokens);

    /// <inheritdoc/>
    public void SetSampling(float temperature, int topK) => session.SetSampling(temperature, topK);

    /// <inheritdoc/>
    public void Generate(int frames, Span<float> audio) => session.Generate(frames, audio);

    /// <inheritdoc/>
    public void Dispose() => session.Dispose();
}
