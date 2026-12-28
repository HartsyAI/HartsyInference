using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Local tool discovery without changing the process environment.</summary>
public sealed class FfmpegRuntimeTests
{
    [Fact]
    public async Task MissingOverrideNeverFallsThroughToHost()
    {
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), "ffmpeg");
        FileNotFoundException error = await Assert.ThrowsAsync<FileNotFoundException>(() =>
            FfmpegRuntime.ResolveAsync(ffmpeg: missing, hostHint: () => throw new InvalidOperationException()));
        Assert.Equal(missing, error.FileName);
    }

    [Fact]
    public async Task EmptySearchReportsBothToolsBeforeDecode()
    {
        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            FfmpegRuntime.ResolveLocalAsync(null, "", null, null, null, null, default));
        Assert.Contains("ffmpeg", error.Message);
        Assert.Contains("ffprobe", error.Message);
        Assert.Contains("paths.ffmpegDir", error.Message);
    }
}
