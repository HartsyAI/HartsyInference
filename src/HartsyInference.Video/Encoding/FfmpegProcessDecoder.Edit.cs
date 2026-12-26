using System.Diagnostics;
using System.Globalization;

namespace HartsyInference.Video.Encoding;

public sealed partial class FfmpegProcessDecoder
{
    // Accept only self-contained video containers. A playlist must never resolve other local files.
    private const string SourceFormats = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm";

    /// <summary>Original playback geometry and duration. Variable-rate clips use presentation time, never frame count divided by nominal fps.</summary>
    public sealed record EditSource(int Width, int Height, double DurationSeconds);

    /// <summary>Probes a local source suitable for lossless assembly. Rejects formats that would change untouched frames.</summary>
    public async Task<EditSource> ProbeEditSourceAsync(string source, CancellationToken cancel)
    {
        string output = await RunEditToolAsync(_ffprobePath, ["-v", "error", "-protocol_whitelist", "file", "-format_whitelist", SourceFormats, "-select_streams", "v:0",
            "-show_entries", "stream=width,height,pix_fmt,start_time,duration:stream_side_data=rotation:format=duration", "-of", "default=nw=1", source], cancel).ConfigureAwait(false);
        Dictionary<string, string> values = new();
        foreach (string line in output.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string[] pair = line.Split('=', 2);
            if (pair.Length == 2 && pair[1] != "N/A") values.TryAdd(pair[0], pair[1]);
        }
        if (!int.TryParse(values.GetValueOrDefault("width"), out int width) || !int.TryParse(values.GetValueOrDefault("height"), out int height)
            || !double.TryParse(values.GetValueOrDefault("duration"), NumberStyles.Float, CultureInfo.InvariantCulture, out double duration)
            || !double.IsFinite(duration) || duration <= 0)
            throw new InvalidDataException("The source needs a video stream and a known duration.");
        if (values.TryGetValue("rotation", out string? rotation) && rotation != "0")
            throw new NotSupportedException("Apply video rotation before editing a range.");
        if (width <= 0 || height <= 0 || width % 2 != 0 || height % 2 != 0 || (long)width * height > 4096 * 2160
            || values.GetValueOrDefault("pix_fmt") != "yuv420p")
            throw new NotSupportedException("Range editing needs even-sized 8-bit YUV 4:2:0 video up to 4K.");
        if (double.TryParse(values.GetValueOrDefault("start_time"), NumberStyles.Float, CultureInfo.InvariantCulture, out double start)
            && Math.Abs(start) > 0.00001)
            throw new NotSupportedException("Range editing needs video that starts at time zero.");
        return new EditSource(width, height, duration);
    }

    /// <summary>Checks the first audio stream against the installed MP4 muxer before an expensive edit.</summary>
    public async Task ValidateEditAudioAsync(string source, string scratchPath, CancellationToken cancel)
    {
        string audio = await RunEditToolAsync(_ffprobePath, ["-v", "error", "-protocol_whitelist", "file",
            "-format_whitelist", SourceFormats, "-select_streams", "a:0", "-show_entries", "stream=index",
            "-of", "csv=p=0", source], cancel).ConfigureAwait(false);
        if (string.IsNullOrWhiteSpace(audio)) return;
        try
        {
            await RunEditToolAsync(_ffmpegPath, ["-nostdin", "-v", "error", "-protocol_whitelist", "file",
                "-format_whitelist", SourceFormats, "-i", source, "-map", "0:a:0", "-c:a", "copy",
                "-frames:a", "1", "-f", "mp4", scratchPath], cancel).ConfigureAwait(false);
        }
        catch (InvalidDataException error)
        {
            throw new NotSupportedException("Cannot preserve the first audio track in MP4. Disable audio preservation or convert the track to AAC.", error);
        }
    }

    /// <summary>Extracts the requested interval as a constant-rate input for a reference-conditioned model.</summary>
    public Task ExtractEditAsync(string source, string target, double start, double end, int fps, CancellationToken cancel) =>
        // A variable-rate gap can otherwise produce a header-only MKV with a successful exit code.
        RunEditToolAsync(_ffmpegPath, ["-nostdin", "-v", "error", "-abort_on", "empty_output", "-noautorotate",
            "-protocol_whitelist", "file", "-format_whitelist", SourceFormats, "-i", source, "-map", "0:v:0", "-an",
            "-vf", FormattableString.Invariant($"trim=start={start:F6}:end={end:F6},setpts=PTS-STARTPTS,fps={fps}"),
            "-c:v", "ffv1", target], cancel);

    /// <summary>Uses the source as the master clock. Only frames whose presentation time falls in [start, end) are overlaid.</summary>
    public Task AssembleEditAsync(string source, EditSource info, string rgbPath, int width, int height, int frames,
        double start, double end, bool preserveAudio, string target, CancellationToken cancel)
    {
        string filter = FormattableString.Invariant($"[1:v]scale={info.Width}:{info.Height},settb=AVTB,setpts=PTS-STARTPTS+{start:F6}/TB[patch];[0:v:0][patch]overlay=enable='gte(t,{start:F6})*lt(t,{end:F6})':repeatlast=1[out]");
        List<string> args = ["-nostdin", "-v", "error", "-noautorotate", "-protocol_whitelist", "file", "-format_whitelist", SourceFormats, "-i", source,
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", $"{width}x{height}", "-framerate",
            (frames / (end - start)).ToString("F8", CultureInfo.InvariantCulture), "-i", rgbPath,
            "-filter_complex", filter, "-map", "[out]", "-fps_mode", "passthrough", "-enc_time_base", "filter",
            "-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p"];
        if (preserveAudio) args.AddRange(["-map", "0:a:0?", "-c:a", "copy"]);
        args.Add(target);
        return RunEditToolAsync(_ffmpegPath, args, cancel);
    }

    private static async Task<string> RunEditToolAsync(string binary, IEnumerable<string> args, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        using Process process = Start(NewStartInfo(binary, args), binary);
        using CancellationTokenRegistration stop = cancel.Register(() =>
        {
            try { process.Kill(entireProcessTree: true); }
            catch (InvalidOperationException) { }
        });
        Task<string> error = process.StandardError.ReadToEndAsync();
        Task<string> output = process.StandardOutput.ReadToEndAsync();
        await process.WaitForExitAsync().ConfigureAwait(false);
        cancel.ThrowIfCancellationRequested();
        string detail = await error.ConfigureAwait(false);
        if (process.ExitCode != 0) throw new InvalidDataException($"Video edit failed: {detail.Trim()}");
        return await output.ConfigureAwait(false);
    }
}
