using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Tests.SpectroStream;
using HartsyInference.Core.Backends;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>Text-to-music sessions over the tiny depthformer (4 codebooks of 11 codes) and the tiny SpectroStream codec read at
/// 4 levels; shared by the CPU and GPU session tests.</summary>
internal sealed class MagentaTinySessionRun : IDisposable
{
    /// <summary>The tiny codebooks' stand-in for the silent codes; the real ones lie past 11.</summary>
    public static readonly int[] Silent = [1, 2, 3, 4];

    public MagentaTinySessionRun()
    {
        Tiny = new MagentaTinyDepthformer();
        Decoder = SpectroStreamDecoder.Load(SpectroStreamFixtures.Tiny with { RvqTruncation = 4 }, SpectroStreamFixtures.TinyWeights);
    }

    public MagentaTinyDepthformer Tiny { get; }

    public SpectroStreamDecoder Decoder { get; }

    /// <summary>The tiny model's options: its silent codes and three style tokens.</summary>
    public static MagentaRtSessionOptions Options(int seed, IReadOnlyList<int>? style = null) => new()
    {
        Seed = seed,
        TopK = 11,
        Style = style ?? [1, 2, 3],
        StyleLevels = 3,
        SilentCodes = Silent,
    };

    /// <summary>One run's output: interleaved audio, codebook-relative codes and every frame's input ids.</summary>
    internal sealed record Output(float[] Audio, int[] Codes, List<int[]> InputIds);

    /// <summary>Generates <paramref name="frames"/> frames, <paramref name="chunk"/> per call, after <paramref name="setup"/>;
    /// <paramref name="during"/> runs inside each frame once it has read its conditioning, and <paramref name="between"/> after
    /// each call, both with the frame count so far.</summary>
    public Output Run(IBackend backend, MagentaRtSessionOptions options, int frames, int chunk,
        Action<MagentaRtSession>? setup = null, Action<MagentaRtSession, long>? during = null,
        Action<MagentaRtSession, long>? between = null)
    {
        using MagentaDepthformer model = Tiny.Model(widen: false);
        backend.PreloadWeights([.. model.EnumerateWeights(), .. Decoder.EnumerateWeights()]);
        using MagentaRtSession session = new(backend, model, Decoder, options);
        List<int[]> ids = [];
        session.FrameStarted = (frame, input) =>
        {
            ids.Add((int[])input.Clone());
            during?.Invoke(session, frame);
        };
        setup?.Invoke(session);
        int perFrame = session.FrameSamples * session.Channels;
        float[] audio = new float[frames * perFrame];
        int[] codes = new int[frames * session.Codebooks];
        for (int start = 0; start < frames; start += chunk)
        {
            int count = Math.Min(chunk, frames - start);
            session.Generate(count, audio.AsSpan(start * perFrame, count * perFrame),
                codes.AsSpan(start * session.Codebooks, count * session.Codebooks));
            between?.Invoke(session, session.FramesGenerated);
        }
        return new Output(audio, codes, ids);
    }

    public void Dispose()
    {
        Decoder.Dispose();
        Tiny.Dispose();
    }
}
