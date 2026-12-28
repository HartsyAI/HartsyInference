using System.Globalization;
using HartsyInference.Core.Logging;

namespace HartsyInference.Video.Encoding;

/// <summary>Encodes a frame stream to an H.264 MP4 by piping raw RGB24 to an <c>ffmpeg</c> child process. Requires ffmpeg on PATH (or pass an explicit path). Throws a clear error if ffmpeg can't be launched — callers can fall back to <see cref="BmpSequenceEncoder"/>.</summary>
public sealed class FfmpegProcessEncoder : IVideoEncoder
{
    private readonly string _ffmpegPath;

    /// <param name="ffmpegPath">The ffmpeg command; null uses <see cref="FfmpegLocator"/> (the <c>paths.ffmpegDir</c> folder, else PATH).</param>
    public FfmpegProcessEncoder(string? ffmpegPath = null) => _ffmpegPath = ffmpegPath ?? FfmpegLocator.Resolve("ffmpeg");

    /// <inheritdoc/>
    public async Task EncodeAsync(IAsyncEnumerable<VideoFrame> frames, string outputPath, int fps, CancellationToken cancellationToken = default)
    {
        await using IAsyncEnumerator<VideoFrame> e = frames.GetAsyncEnumerator(cancellationToken);
        if (!await e.MoveNextAsync())
            throw new InvalidOperationException("No frames to encode.");
        VideoFrame first = e.Current;

        List<string> args = ["-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
            $"{first.Width}x{first.Height}", "-framerate", fps.ToString(CultureInfo.InvariantCulture), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", outputPath];
        using FfmpegProcess child = new(_ffmpegPath, args, cancellationToken, input: true);
        Stream stdin = child.Input;
        do
        {
            VideoFrame frame = e.Current;
            if (frame.Width != first.Width || frame.Height != first.Height ||
                frame.Rgb.Length != checked(first.Width * first.Height * 3))
                throw new InvalidDataException("Expected equal-size RGB24 frames.");
            await stdin.WriteAsync(frame.Rgb, cancellationToken).ConfigureAwait(false);
        }
        while (await e.MoveNextAsync().ConfigureAwait(false));
        stdin.Close();
        await child.CompleteAsync().ConfigureAwait(false);
        Logs.Info($"Encoded video → {outputPath}");
    }
}
