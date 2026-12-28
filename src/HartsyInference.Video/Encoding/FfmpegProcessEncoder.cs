using System.Globalization;
using HartsyInference.Core.Logging;

namespace HartsyInference.Video.Encoding;

/// <summary>Streams RGB24 frames into a fixed FFmpeg output profile, optionally muxing interleaved stereo PCM.</summary>
public sealed class FfmpegProcessEncoder : IVideoEncoder
{
    private readonly string _ffmpegPath;

    /// <summary>Container and quality presets. Default preserves the original encoder's x264 defaults.</summary>
    public enum Profile { Default, H264, H265, WebM, ProRes, Gif, PaletteGif, WebP }

    /// <summary>A caller-owned raw stereo float32 little-endian audio file.</summary>
    public sealed record Soundtrack(string Path, int SampleRate);

    /// <summary>Use the supplied executable, or the configured installation and PATH.</summary>
    public FfmpegProcessEncoder(string? ffmpegPath = null) => _ffmpegPath = ffmpegPath ?? FfmpegLocator.Resolve("ffmpeg");

    /// <inheritdoc/>
    public Task EncodeAsync(IAsyncEnumerable<VideoFrame> frames, string outputPath, int fps, CancellationToken cancellationToken = default) =>
        EncodeAsync(frames, outputPath, fps.ToString(CultureInfo.InvariantCulture), Profile.Default, null, cancellationToken);

    /// <summary>Encode at a positive decimal or rational frame rate, preserving the profile's audio and looping options.</summary>
    public async Task EncodeAsync(IAsyncEnumerable<VideoFrame> frames, string outputPath, string rate, Profile profile,
        Soundtrack? audio = null, CancellationToken cancel = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(rate);
        string[] parts = rate.Split('/');
        if (parts.Length > 2 || parts.Any(part => !double.TryParse(part, NumberStyles.AllowDecimalPoint,
            CultureInfo.InvariantCulture, out double value) || !double.IsFinite(value) || value <= 0))
            throw new ArgumentException("Expected a positive frame rate.", nameof(rate));
        await using IAsyncEnumerator<VideoFrame> source = frames.GetAsyncEnumerator(cancel);
        if (!await source.MoveNextAsync().ConfigureAwait(false)) throw new InvalidOperationException("No frames to encode.");
        VideoFrame first = source.Current;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(first.Width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(first.Height);
        List<string> args = ["-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
            $"{first.Width}x{first.Height}", "-framerate", rate, "-i", "-"];
        if (audio != null && SupportsAudio(profile))
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(audio.SampleRate);
            args.AddRange(["-f", "f32le", "-ar", audio.SampleRate.ToString(CultureInfo.InvariantCulture), "-ac", "2",
                "-i", audio.Path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", profile == Profile.WebM ? "libopus" : "aac",
                "-b:a", "192k", "-shortest"]);
        }
        args.AddRange(VideoArguments(profile));
        args.Add(outputPath);
        using FfmpegProcess child = new(_ffmpegPath, args, cancel, input: true);
        Stream stdin = child.Input;
        try
        {
            do
            {
                cancel.ThrowIfCancellationRequested();
                VideoFrame frame = source.Current;
                if (frame.Width != first.Width || frame.Height != first.Height ||
                    frame.Rgb.Length != checked(first.Width * first.Height * 3))
                    throw new InvalidDataException("Expected equal-size RGB24 frames.");
                await stdin.WriteAsync(frame.Rgb, cancel).ConfigureAwait(false);
            }
            while (await source.MoveNextAsync().ConfigureAwait(false));
            stdin.Close();
            await child.CompleteAsync().ConfigureAwait(false);
        }
        catch (IOException) when (cancel.IsCancellationRequested)
        {
            throw new OperationCanceledException(cancel);
        }
        Logs.Info($"Encoded video → {outputPath}");
    }

    /// <summary>Whether the output profile carries an audio stream.</summary>
    public static bool SupportsAudio(Profile profile) =>
        profile is Profile.Default or Profile.H264 or Profile.H265 or Profile.WebM or Profile.ProRes;

    private static string[] VideoArguments(Profile profile) => profile switch
    {
        Profile.Default => ["-c:v", "libx264", "-pix_fmt", "yuv420p"],
        Profile.H264 => ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19"],
        Profile.H265 => ["-c:v", "libx265", "-pix_fmt", "yuv420p"],
        Profile.WebM => ["-pix_fmt", "yuv420p", "-crf", "23"],
        Profile.ProRes => ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
        Profile.Gif => [],
        Profile.PaletteGif => ["-filter_complex", "split=2 [a][b]; [a] palettegen [pal]; [b] [pal] paletteuse"],
        Profile.WebP => ["-c:v", "libwebp", "-lossless", "0", "-q:v", "95", "-loop", "0"],
        _ => throw new ArgumentOutOfRangeException(nameof(profile)),
    };
}
