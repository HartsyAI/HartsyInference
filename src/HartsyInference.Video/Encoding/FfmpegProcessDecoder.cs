using System.Globalization;
using System.Text.Json;

namespace HartsyInference.Video.Encoding;

/// <summary>Decodes a video container to raw RGB24 frames by shelling out to <c>ffprobe</c>/<c>ffmpeg</c>
/// (child processes — the pure-C# rule bans native LIBRARIES, and <see cref="FfmpegProcessEncoder"/> set
/// the subprocess precedent). Throws a clear install hint when the binaries are missing. Uses PATH binaries
/// by default, or the folder named by the <c>paths.ffmpegDir</c> setting (see <see cref="FfmpegLocator"/>).</summary>
public sealed partial class FfmpegProcessDecoder(string? ffmpegPath = null, string? ffprobePath = null)
{
    private readonly string _ffmpegPath = ffmpegPath ?? FfmpegLocator.Resolve("ffmpeg");
    private readonly string _ffprobePath = ffprobePath ?? FfmpegLocator.Resolve("ffprobe");

    /// <summary>Decoded clip: frames are row-major RGB24, all the same size.</summary>
    public sealed record Result(List<byte[]> Frames, int Width, int Height, double Fps);

    /// <summary>Decodes container bytes (written to a temp file — many containers need seekable input).</summary>
    public Task<Result> DecodeAsync(byte[] container, string? formatHint, CancellationToken cancel = default) =>
        DecodeAsync(container, formatHint, maxFrames: null, scaleWidth: null, scaleHeight: null, cancel);

    /// <summary>Container-bytes variant of <see cref="DecodeFileAsync(string, int?, int?, int?, CancellationToken)"/>:
    /// the frame cap and ffmpeg-side scale run before frames cross the pipe, so a long HD clip never materializes.</summary>
    public async Task<Result> DecodeAsync(byte[] container, string? formatHint, int? maxFrames, int? scaleWidth,
        int? scaleHeight, CancellationToken cancel = default, bool letterbox = false, double? maxSeconds = null)
    {
        string temp = Path.Combine(Path.GetTempPath(), $"hartsy-dec-{Guid.NewGuid():N}.{SafeExtension(formatHint)}");
        try
        {
            await File.WriteAllBytesAsync(temp, container, cancel).ConfigureAwait(false);
            return await DecodeFileAsync(temp, maxFrames, scaleWidth, scaleHeight, cancel, letterbox, maxSeconds).ConfigureAwait(false);
        }
        finally
        {
            try { File.Delete(temp); } catch (IOException) { }
        }
    }

    /// <summary>Decodes only the frames <paramref name="select"/> picks, at source size. It gets the clip's frame count and rate and
    /// returns ascending indices, which may repeat. When the clip holds fewer frames than its header says, the last decoded frame
    /// stands in for the missing ones.</summary>
    public static Task<(List<byte[]> Frames, int Width, int Height)> DecodeSelectedAsync(byte[] container, string? formatHint,
        Func<int, double, int[]> select, CancellationToken cancel = default)
    {
        return new FfmpegProcessDecoder().SelectFramesAsync(container, formatHint, select, cancel);
    }

    /// <summary>Selects frames with this decoder's resolved tools.</summary>
    public async Task<(List<byte[]> Frames, int Width, int Height)> SelectFramesAsync(byte[] container, string? formatHint,
        Func<int, double, int[]> select, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(container);
        ArgumentNullException.ThrowIfNull(select);
        string temp = Path.Combine(Path.GetTempPath(), $"hartsy-dec-{Guid.NewGuid():N}.{SafeExtension(formatHint)}");
        try
        {
            await File.WriteAllBytesAsync(temp, container, cancel).ConfigureAwait(false);
            StreamInfo info = await ProbeStreamAsync(temp, cancel).ConfigureAwait(false);
            int[] indices = select(info.FrameCount, info.Fps);
            for (int i = 1; i < indices.Length; i++)
                if (indices[i] < indices[i - 1])
                    throw new ArgumentException($"The selected frames must ascend; frame {indices[i]} follows frame {indices[i - 1]}.", nameof(select));
            List<byte[]> picked = new(indices.Length);
            int index = 0;
            byte[]? last = null;
            await foreach (ReadOnlyMemory<byte> frame in StreamFramesAsync(temp, info.Width, info.Height, cancel).ConfigureAwait(false))
            {
                if (picked.Count == indices.Length) break;
                last = frame.ToArray();
                while (picked.Count < indices.Length && indices[picked.Count] == index) picked.Add(last);
                index++;
            }
            if (last is null) throw new InvalidOperationException("ffmpeg produced no frames for the video.");
            while (picked.Count < indices.Length) picked.Add(last);
            return (picked, info.Width, info.Height);
        }
        finally
        {
            try { File.Delete(temp); } catch (IOException) { }
        }
    }

    /// <summary>Decodes a video file on disk.</summary>
    public Task<Result> DecodeFileAsync(string path, CancellationToken cancel = default) =>
        DecodeFileAsync(path, maxFrames: null, scaleWidth: null, scaleHeight: null, cancel);

    /// <summary>Decodes a video file on disk, optionally capped to <paramref name="maxFrames"/> (<c>-frames:v</c>) and
    /// resampled ffmpeg-side to <paramref name="scaleWidth"/>×<paramref name="scaleHeight"/> (<c>-vf scale</c>); a null
    /// scale dimension keeps the probed source size. <paramref name="maxSeconds"/> stops decoding after that much input.</summary>
    public async Task<Result> DecodeFileAsync(string path, int? maxFrames, int? scaleWidth, int? scaleHeight,
        CancellationToken cancel = default, bool letterbox = false, double? maxSeconds = null)
    {
        if (maxFrames is <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxFrames), $"maxFrames must be positive; got {maxFrames}.");
        if (maxSeconds is <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxSeconds), $"maxSeconds must be positive; got {maxSeconds}.");
        if (scaleWidth is <= 0 || scaleHeight is <= 0)
            throw new ArgumentOutOfRangeException(nameof(scaleWidth), $"Scale dimensions must be positive; got {scaleWidth}x{scaleHeight}.");
        StreamInfo info = await ReadInfoAsync(path, cancel).ConfigureAwait(false);
        int width = info.Width, height = info.Height;
        int outWidth = scaleWidth ?? width;
        int outHeight = scaleHeight ?? height;
        // A bare scale=W:H shears the source when the aspects differ. Letterboxing (fit inside, centre on black) is
        // what Wan2.2's padding_resize does, and the pose skeleton it produces has to land on the body.
        string filter = letterbox
            ? $"scale={outWidth}:{outHeight}:force_original_aspect_ratio=decrease,"
                + $"pad={outWidth}:{outHeight}:(ow-iw)/2:(oh-ih)/2:black"
            : $"scale={outWidth}:{outHeight}";
        List<string> args = ["-nostdin", "-v", "error"];
        if (maxSeconds.HasValue) args.AddRange(["-t", maxSeconds.Value.ToString(CultureInfo.InvariantCulture)]);
        args.AddRange(["-i", path, "-map", "0:v:0"]);
        if (scaleWidth != null || scaleHeight != null) args.AddRange(["-vf", filter]);
        if (maxFrames.HasValue) args.AddRange(["-frames:v", maxFrames.Value.ToString(CultureInfo.InvariantCulture)]);
        List<byte[]> frames = [];
        await foreach (ReadOnlyMemory<byte> frame in ReadFramesAsync(args, outWidth, outHeight, cancel).ConfigureAwait(false))
            frames.Add(frame.ToArray());
        if (frames.Count == 0)
            throw new InvalidOperationException($"ffmpeg produced no frames ({outWidth}x{outHeight}).");
        return new Result(frames, outWidth, outHeight, info.Fps > 0 ? info.Fps : 25);
    }

    /// <summary>A video stream's size, frame rate and frame count.</summary>
    /// <param name="FrameCount">The container's frame count, or duration × fps when the container does not record it.</param>
    public sealed record StreamInfo(int Width, int Height, double Fps, int FrameCount);

    /// <summary>Reads the first video stream's size, frame rate and frame count without decoding it.</summary>
    public async Task<StreamInfo> ProbeStreamAsync(string path, CancellationToken cancel = default)
    {
        StreamInfo info = await ReadInfoAsync(path, cancel).ConfigureAwait(false);
        if (info.Fps <= 0) throw new InvalidOperationException("The video has no usable frame rate.");
        if (info.FrameCount <= 0) throw new InvalidOperationException("The video has neither a frame count nor a usable duration.");
        return info;
    }

    /// <summary>Reads still or video dimensions without requiring a duration or frame rate.</summary>
    public async Task<(int Width, int Height)> DimensionsAsync(string path, CancellationToken cancel = default)
    {
        StreamInfo info = await ReadInfoAsync(path, cancel).ConfigureAwait(false);
        return (info.Width, info.Height);
    }

    private async Task<StreamInfo> ReadInfoAsync(string path, CancellationToken cancel)
    {
        string output = await FfmpegProcess.RunAsync(_ffprobePath, ["-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames:format=duration", "-of", "json", "-i", path],
            cancel).ConfigureAwait(false);
        using JsonDocument json = JsonDocument.Parse(output);
        JsonElement root = json.RootElement;
        if (!root.TryGetProperty("streams", out JsonElement streams) || streams.GetArrayLength() == 0)
            throw new InvalidDataException("The input contains no video stream.");
        JsonElement stream = streams[0];
        int width = Integer(stream, "width"), height = Integer(stream, "height");
        if (width <= 0 || height <= 0) throw new InvalidDataException("Invalid video dimensions.");
        double fps = 0;
        if (stream.TryGetProperty("r_frame_rate", out JsonElement rate) &&
            rate.ToString().Split('/') is [string numerator, string denominator] &&
            int.TryParse(numerator, out int n) && int.TryParse(denominator, out int d) && n > 0 && d > 0)
            fps = (double)n / d;
        int count = Integer(stream, "nb_frames");
        if (count <= 0 && root.TryGetProperty("format", out JsonElement format) &&
            format.TryGetProperty("duration", out JsonElement duration) &&
            double.TryParse(duration.ToString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double seconds) &&
            seconds * fps is > 0 and <= int.MaxValue)
            count = (int)Math.Round(seconds * fps);
        return new(width, height, fps, count);

        static int Integer(JsonElement element, string key) =>
            element.TryGetProperty(key, out JsonElement value) && int.TryParse(value.ToString(), out int number) ? number : 0;
    }

    /// <summary>Streams the first video stream's frames at source size as RGB24, in decode order, without holding the clip.
    /// Each yielded buffer is reused for the next frame: copy what you keep before advancing. Only the first video stream is
    /// decoded (<c>-map 0:v:0</c>, matching the probe) and rotation metadata is ignored (<c>-noautorotate</c>), so every frame
    /// has the probed <paramref name="width"/>×<paramref name="height"/>.</summary>
    /// <exception cref="InvalidOperationException">ffmpeg exits non-zero, or its output ends inside a frame.</exception>
    public IAsyncEnumerable<ReadOnlyMemory<byte>> StreamFramesAsync(string path, int width, int height,
        CancellationToken cancel = default) =>
        ReadFramesAsync(["-nostdin", "-v", "error", "-noautorotate", "-i", path, "-map", "0:v:0"], width, height, cancel);

    private async IAsyncEnumerable<ReadOnlyMemory<byte>> ReadFramesAsync(List<string> args, int width, int height,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancel)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        byte[] buffer = new byte[checked(width * height * 3)];
        args.AddRange(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
        using FfmpegProcess child = new(_ffmpegPath, args, cancel);
        Stream stdout = child.Output;
        while (true)
        {
            int read = await stdout.ReadAtLeastAsync(buffer, buffer.Length, false, cancel).ConfigureAwait(false);
            if (read == 0) break;
            if (read != buffer.Length) throw new InvalidOperationException("FFmpeg output ended inside a frame.");
            yield return buffer;
        }
        await child.CompleteAsync().ConfigureAwait(false);
    }

    /// <summary>A container extension safe to put in a temp file name: ASCII letters and digits only, else <c>bin</c>.</summary>
    internal static string SafeExtension(string? formatHint)
    {
        if (string.IsNullOrEmpty(formatHint) || formatHint.Length > 16) return "bin";
        foreach (char c in formatHint)
            if (!char.IsAsciiLetterOrDigit(c)) return "bin";
        return formatHint;
    }
}
