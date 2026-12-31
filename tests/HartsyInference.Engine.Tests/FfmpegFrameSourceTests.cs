using System.Diagnostics;
using System.Globalization;
using HartsyInference.Engine.Requests;
using HartsyInference.Core.Imaging;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine.Tests;

/// <summary>Skips a test when <c>ffmpeg</c>/<c>ffprobe</c> are not on PATH; a skip is reported, never counted as a pass.</summary>
public sealed class FfmpegFactAttribute : FactAttribute
{
    public FfmpegFactAttribute()
    {
        if (!OnPath("ffmpeg") || !OnPath("ffprobe"))
            Skip = "SKIPPED: ffmpeg/ffprobe are not on PATH; the video frame source did not run.";
    }

    private static bool OnPath(string tool)
    {
        try
        {
            using Process p = Process.Start(new ProcessStartInfo(tool, "-version") { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false })!;
            p.WaitForExit(10_000);
            return p.ExitCode == 0;
        }
        catch
        {
            return false;
        }
    }
}

/// <summary>The ffmpeg frame source on a clip ffmpeg itself generates: the sampled indices and timestamps follow the plan, and
/// frames come at source size.</summary>
public sealed class FfmpegFrameSourceTests
{
    [FfmpegFact]
    public async Task MuxBoundsPaddedAndLongSoundtracksToVideo()
    {
        string dir = FrameWriter.WriteFrames(Enumerable.Range(0, 6).Select(_ => new byte[16 * 16 * 3]).ToArray(),
            16, 16, Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        try
        {
            foreach (int samples in new[] { 4410, 10584, 44100 })
            {
                AudioBuffer audio = AudioBuffer.FromChannels([new float[samples], new float[samples]], 44100);
                VideoOutputWriter.Written output = VideoOutputWriter.Finish(dir, audio, 25);
                Assert.NotNull(output.Mp4Path);
                ProcessStartInfo info = new("ffprobe") { UseShellExecute = false, RedirectStandardOutput = true };
                foreach (string arg in new[] { "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration", "-of", "csv=p=0", output.Mp4Path })
                    info.ArgumentList.Add(arg);
                using Process probe = Process.Start(info)!;
                string duration = await probe.StandardOutput.ReadToEndAsync();
                await probe.WaitForExitAsync();
                Assert.Equal(0, probe.ExitCode);
                Assert.InRange(double.Parse(duration, CultureInfo.InvariantCulture), 0.239, 0.241);
            }
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [FfmpegFact]
    public async Task SamplesOneFramePerSecondAtSourceSize()
    {
        string clip = Path.Combine(Path.GetTempPath(), $"hartsy-testsrc-{Guid.NewGuid():N}.mp4");
        using (Process gen = Process.Start(new ProcessStartInfo("ffmpeg",
                   $"-v error -f lavfi -i testsrc=duration=5:size=160x120:rate=10 -pix_fmt yuv420p \"{clip}\"") { UseShellExecute = false })!)
        {
            await gen.WaitForExitAsync();
            Assert.True(gen.ExitCode == 0, $"ffmpeg could not generate the test clip (exit {gen.ExitCode}).");
        }
        try
        {
            using FfmpegFrameSource source = new(clip, new VideoFrameSamplingOptions(Fps: 1.0));
            List<TimedRgbFrame> frames = [];
            await foreach (TimedRgbFrame frame in source.ReadAsync()) frames.Add(frame);

            // 50 frames at 10 fps, 1 fps sampling: ceil(5) = 5 frames at int(linspace(0, 49, 5)) = 0, 12, 24, 36, 49.
            Assert.Equal([0.0, 1.2, 2.4, 3.6, 4.9], frames.Select(f => Math.Round(f.TimestampSeconds, 6)).ToArray());
            Assert.All(frames, f => Assert.Equal((160, 120, 160 * 120 * 3), (f.Frame.Width, f.Frame.Height, f.Frame.Rgb.Length)));
            Assert.NotEqual(frames[0].Frame.Rgb.ToArray(), frames[^1].Frame.Rgb.ToArray());
        }
        finally
        {
            File.Delete(clip);
        }
    }
}
