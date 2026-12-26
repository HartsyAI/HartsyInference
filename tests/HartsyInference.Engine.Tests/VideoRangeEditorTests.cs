using System.Diagnostics;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine.Tests;

public sealed class VideoRangeEditorTests
{
    private static VideoRequest Input(byte[] source)
    {
        ReferenceVideo clip = new() { Video = new VideoClip { Data = source, Format = "mp4" } };
        return new VideoRequest { Prompt = "Replace the background", ReferenceVideos = [clip, clip] };
    }

    [Theory]
    [InlineData(-1, 1)]
    [InlineData(2, 2)]
    [InlineData(3, 2)]
    [InlineData(double.NaN, 1)]
    [InlineData(0, double.PositiveInfinity)]
    public void InvalidRange(double start, double end) =>
        Assert.Throws<ArgumentException>(() => VideoRangeEditor.Validate(Input([1]), new(start, end)));

    [Fact]
    public void RefusesMissingSourceAndCompetingTimelineOperations()
    {
        VideoEditRange range = new(0, 1);
        VideoRequest input = Input([1]);
        Assert.Throws<ArgumentException>(() => VideoRangeEditor.Validate(input with { ReferenceVideos = null }, range));
        Assert.Throws<ArgumentException>(() => VideoRangeEditor.Validate(input with { VideoBoomerang = true }, range));
        Assert.Throws<ArgumentException>(() => VideoRangeEditor.Validate(input with { TrimVideoEndFrames = 1 }, range));
        Assert.Throws<ArgumentException>(() => VideoRangeEditor.Validate(input with { DrivingVideo = input.ReferenceVideos![0].Video }, range));
    }

    [FfmpegFact]
    public async Task ExtractionKeepsFirstTrackEvenWhenSecondTrackIsLarger()
    {
        DirectoryInfo dir = Directory.CreateTempSubdirectory();
        try
        {
            string source = Path.Combine(dir.FullName, "two-tracks.mp4");
            string selection = Path.Combine(dir.FullName, "selection.mkv");
            await RunAsync("ffmpeg", "-v error -f lavfi -i color=red:size=64x48:rate=10:duration=1 "
                + "-f lavfi -i color=blue:size=128x96:rate=10:duration=1 "
                + $"-map 0:v -map 1:v -disposition:v:0 0 -disposition:v:1 default -c:v libx264 \"{source}\"");
            FfmpegProcessDecoder decoder = new();
            FfmpegProcessDecoder.EditSource info = await decoder.ProbeEditSourceAsync(source, default);
            Assert.Equal((64, 48), (info.Width, info.Height));
            await decoder.ExtractEditAsync(source, selection, 0, 0.5, 10, default);
            FfmpegProcessDecoder.StreamInfo clip = await decoder.ProbeStreamAsync(selection);
            Assert.Equal((info.Width, info.Height), (clip.Width, clip.Height));
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [FfmpegFact]
    public async Task IncompatibleAudioFailsBeforeInferenceOnlyWhenPreserved()
    {
        DirectoryInfo dir = Directory.CreateTempSubdirectory();
        try
        {
            string source = Path.Combine(dir.FullName, "mulaw.mov");
            await RunAsync("ffmpeg", "-v error -f lavfi -i color=size=64x48:rate=10:duration=2 "
                + $"-f lavfi -i anullsrc=duration=2 -c:a pcm_mulaw -c:v libx264 \"{source}\"");
            VideoRequest input = Input(await File.ReadAllBytesAsync(source));
            Task<VideoGenerationResult> Stop(VideoRequest _) => throw new OperationCanceledException("Reached inference");
            NotSupportedException error = await Assert.ThrowsAsync<NotSupportedException>(() =>
                VideoRangeEditor.RenderAsync(input, new(0.5, 1.5), 10, Stop, default));
            Assert.Contains("audio", error.Message);
            await Assert.ThrowsAsync<OperationCanceledException>(() =>
                VideoRangeEditor.RenderAsync(input, new(0.5, 1.5, false), 10, Stop, default));
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [FfmpegFact]
    public async Task EmptyPresentationIntervalFailsBeforeGeneration()
    {
        DirectoryInfo dir = Directory.CreateTempSubdirectory();
        try
        {
            string source = Path.Combine(dir.FullName, "gap.mp4");
            await RunAsync("ffmpeg", "-v error -f lavfi -i testsrc2=duration=1:size=64x48:rate=16 "
                + $"-vf \"select='not(eq(n,7))'\" -fps_mode vfr -c:v libx264 \"{source}\"");
            VideoRequest input = Input(await File.ReadAllBytesAsync(source));
            Task<VideoGenerationResult> Stop(VideoRequest _) => throw new OperationCanceledException("Reached inference");

            // Frame 7 is missing and frame 8 falls on the exclusive end.
            await Assert.ThrowsAsync<InvalidDataException>(() =>
                VideoRangeEditor.RenderAsync(input, new(7d / 16, 8d / 16), 16, Stop, default));
            await Assert.ThrowsAsync<OperationCanceledException>(() =>
                VideoRangeEditor.RenderAsync(input, new(8d / 16, 9d / 16), 16, Stop, default));
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [FfmpegFact]
    public async Task EditKeepsSourceTimelineAndUnselectedFrames()
    {
        foreach (bool variable in new[] { false, true })
        {
            DirectoryInfo dir = Directory.CreateTempSubdirectory();
            try
            {
                string source = Path.Combine(dir.FullName, "source.mp4");
                string output = Path.Combine(dir.FullName, "result.mp4");
                string audio = variable ? "-f lavfi -i anullsrc=duration=2 -c:a aac" : "";
                string rate = variable ? "-vf \"select='not(eq(n,2)+eq(n,8)+eq(n,13))'\" -fps_mode vfr" : "";
                await RunAsync("ffmpeg", $"-v error -f lavfi -i testsrc2=duration=2:size=64x48:rate=10 {audio} {rate} -c:v libx264 -pix_fmt yuv420p \"{source}\"");
                VideoRequest input = Input(await File.ReadAllBytesAsync(source));
                Task<VideoGenerationResult> Edit(VideoRequest selection)
                {
                    Assert.Same(input.ReferenceVideos![1], selection.ReferenceVideos![1]);
                    Assert.NotSame(input.ReferenceVideos[0], selection.ReferenceVideos[0]);
                    VideoFrame black = new() { Index = 0, Rgb = new byte[64 * 48 * 3], Width = 64, Height = 48 };
                    return Task.FromResult(VideoGenerationResult.FromFrames([black, black with { Index = 1 }]));
                }
                VideoClip result = await VideoRangeEditor.RenderAsync(input, new(0.5, 1.5), 10, Edit, default);
                await File.WriteAllBytesAsync(output, result.Data);
                string times = "-v error -select_streams v:0 -show_entries frame=pts_time -of csv=p=0";
                string OriginalTimes(string data) => string.Join('\n', data.Split('\n').Select(row => row.Split(',')[0].Trim()).Where(s => s.Length > 0));
                string original = OriginalTimes(await RunAsync("ffprobe", $"{times} \"{source}\""));
                Assert.Equal(original, OriginalTimes(await RunAsync("ffprobe", $"{times} \"{output}\"")));
                string[] before = await FrameHashes(source);
                string[] after = await FrameHashes(output);
                Assert.Equal(before.Length, after.Length);
                int index = 0;
                foreach (string time in original.Split('\n'))
                {
                    double pts = double.Parse(time, System.Globalization.CultureInfo.InvariantCulture);
                    Assert.Equal(pts < 0.5 || pts >= 1.5, before[index] == after[index]);
                    index++;
                }
                if (variable)
                {
                    string audioTimes = "-v error -select_streams a:0 -show_entries packet=pts_time,size -of csv=p=0";
                    string packets = await RunAsync("ffprobe", $"{audioTimes} \"{source}\"");
                    Assert.NotEmpty(packets);
                    Assert.Equal(packets, await RunAsync("ffprobe", $"{audioTimes} \"{output}\""));
                }
                await Assert.ThrowsAsync<ArgumentException>(() => VideoRangeEditor.RenderAsync(input, new(0, 3), 10, Edit, default));
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => VideoRangeEditor.RenderAsync(input, new(0, 1), 10, Edit, new(true)));
            }
            finally
            {
                dir.Delete(recursive: true);
            }
        }
    }

    private static async Task<string[]> FrameHashes(string path)
    {
        string md5 = await RunAsync("ffmpeg", $"-v error -i \"{path}\" -an -fps_mode passthrough -f framemd5 -");
        return md5.Split('\n').Where(line => line.Contains(',') && !line.StartsWith('#')).Select(line => line.Split(',')[^1].Trim()).ToArray();
    }

    private static async Task<string> RunAsync(string tool, string args)
    {
        using Process process = Process.Start(new ProcessStartInfo(tool, args) { UseShellExecute = false, RedirectStandardOutput = true })!;
        string text = await process.StandardOutput.ReadToEndAsync();
        await process.WaitForExitAsync();
        Assert.Equal(0, process.ExitCode);
        return text;
    }
}
