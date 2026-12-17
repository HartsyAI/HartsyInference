using HartsyInference.Core.Backends;

namespace HartsyInference.Audio.Watermark;

/// <summary>Puts a short payload into audio so that it can be read back later, under what a listener hears. One owner for every model whose output carries a mark;
/// <see cref="SilentCipher.SilentCipherEmbedder"/> is the implementation.</summary>
public interface IAudioWatermarkEmbedder
{
    /// <summary>Bytes of payload this embedder carries.</summary>
    int PayloadBytes { get; }

    /// <summary>The mono audio with <paramref name="payload"/> embedded, at the same sample rate and length.</summary>
    /// <param name="backend">Backend the networks run on.</param>
    /// <param name="pcm">Mono samples in [-1, 1].</param>
    /// <param name="sampleRate">Sample rate of <paramref name="pcm"/>; the implementation resamples to its own rate and back.</param>
    /// <param name="payload"><see cref="PayloadBytes"/> bytes.</param>
    /// <exception cref="ArgumentException">The payload has the wrong length.</exception>
    float[] Embed(IBackend backend, ReadOnlySpan<float> pcm, int sampleRate, ReadOnlySpan<byte> payload);
}

/// <summary>Reads the payload an <see cref="IAudioWatermarkEmbedder"/> put into audio.</summary>
public interface IAudioWatermarkDetector
{
    /// <summary>Reads the payload of mono audio at <paramref name="sampleRate"/>; <see cref="WatermarkReading.Found"/> is false when none could be read.</summary>
    WatermarkReading Detect(IBackend backend, ReadOnlySpan<float> pcm, int sampleRate);
}

/// <summary>What a detector read.</summary>
/// <param name="Found">A payload was read.</param>
/// <param name="Payload">The payload bytes (empty when none was found).</param>
/// <param name="Confidence">Share of the repeated message blocks that agree with the payload, in [0, 1] (0 when none was found).</param>
public sealed record WatermarkReading(bool Found, byte[] Payload, double Confidence)
{
    /// <summary>A reading that found nothing.</summary>
    public static WatermarkReading None { get; } = new(false, [], 0.0);
}
