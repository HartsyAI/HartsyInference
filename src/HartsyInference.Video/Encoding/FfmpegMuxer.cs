using System.Globalization;
using HartsyInference.Core.Logging;

namespace HartsyInference.Video.Encoding;

/// <summary>Muxes an already-written PNG frame sequence, plus an optional soundtrack, into a playable H.264 MP4 by
/// invoking <c>ffmpeg</c>. Unlike <see cref="FfmpegProcessEncoder"/> this reads the frames back off disk rather than
/// streaming raw RGB, so it can run after the frames are written and can carry an audio track.</summary>
public static class FfmpegMuxer
{
    /// <summary>Writes <paramref name="outputPath"/> from <c>frame_%04d.png</c> in <paramref name="frameDir"/>.
    /// Returns false (having logged) when ffmpeg is absent or fails — the frames on disk remain the source of
    /// truth, so a missing container is a degraded result, never a failed generation.</summary>
    public static bool TryMux(string frameDir, int fps, string? audioWavPath, string outputPath, string ffmpegPath = "ffmpeg") =>
        TryMuxAsync(frameDir, fps, audioWavPath, outputPath, ffmpegPath, default).GetAwaiter().GetResult();

    /// <summary>Mux a numbered PNG sequence with optional audio and cancellable process cleanup.</summary>
    public static async Task<bool> TryMuxAsync(string frameDir, int fps, string? audioWavPath, string outputPath,
        string ffmpegPath, CancellationToken cancel)
    {
        List<string> args = ["-nostdin", "-v", "error", "-y", "-framerate", fps.ToString(CultureInfo.InvariantCulture),
            "-i", Path.Combine(frameDir, "frame_%04d.png")];
        bool hasAudio = !string.IsNullOrEmpty(audioWavPath) && File.Exists(audioWavPath);
        if (hasAudio) args.AddRange(["-i", audioWavPath!]);
        args.AddRange(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]);
        try
        {
            if (hasAudio)
            {
                // With -shortest, AAC can keep a padded tail well past a short image sequence.
                // Use the actual numbered input length, including clips whose soundtrack needs padding.
                int frames = 0;
                int start = File.Exists(Path.Combine(frameDir, "frame_0000.png")) ? 0 : 1;
                while (File.Exists(Path.Combine(frameDir, FormattableString.Invariant($"frame_{start + frames:D4}.png"))))
                {
                    cancel.ThrowIfCancellationRequested();
                    frames++;
                }
                if (frames == 0 || fps <= 0)
                    throw new InvalidDataException("Muxing requires a numbered sequence and positive frame rate.");
                args.AddRange(["-c:a", "aac", "-b:a", "192k", "-af", "apad", "-t", ((double)frames / fps).ToString("F9", CultureInfo.InvariantCulture)]);
            }
            args.Add(outputPath);
            string binary = ffmpegPath == "ffmpeg" ? FfmpegLocator.Resolve("ffmpeg") : ffmpegPath;
            await FfmpegProcess.RunAsync(binary, args, cancel).ConfigureAwait(false);
            Logs.Info($"Muxed {outputPath}{(hasAudio ? " (with audio)" : "")}");
            return true;
        }
        catch (Exception ex) when (ex is InvalidOperationException or IOException or InvalidDataException or ArgumentException)
        {
            Logs.Warning($"MP4 mux skipped (ffmpeg unavailable?) — PNG frames were written. {ex.Message}");
            return false;
        }
    }
}
