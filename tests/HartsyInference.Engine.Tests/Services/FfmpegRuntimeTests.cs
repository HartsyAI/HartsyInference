using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Video.Encoding;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Local tool discovery without changing the process environment.</summary>
public sealed class FfmpegRuntimeTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("media tools Ω ").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    [Fact]
    public async Task MissingOverrideNeverFallsThroughToHost()
    {
        string missing = Path.Combine(_root, "ffmpeg");
        FileNotFoundException error = await Assert.ThrowsAsync<FileNotFoundException>(() =>
            FfmpegRuntime.ResolveAsync(ffmpeg: missing, hostHint: () => throw new InvalidOperationException()));
        Assert.Equal(missing, error.FileName);
    }

    [Fact]
    public async Task EmptySearchReportsBothToolsBeforeDecode()
    {
        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            FfmpegRuntime.ResolveLocalAsync(null, ".", null, null, null, null, default));
        Assert.Contains("ffmpeg", error.Message);
        Assert.Contains("ffprobe", error.Message);
        Assert.Contains("paths.ffmpegDir", error.Message);
    }

    [Fact]
    public void RequestCannotSelectExecutablesOrOptIntoInstallation()
    {
        bool consent = EngineKnobs.InstallFfmpeg.HostValue;
        string? directory = EngineKnobs.FfmpegDir.HostValue;
        using IDisposable scope = KnobProfile.Create("request").With(EngineKnobs.InstallFfmpeg, !consent)
            .With(EngineKnobs.FfmpegDir, _root).Push();
        Assert.Equal(consent, EngineKnobs.InstallFfmpeg.HostValue);
        Assert.Equal(directory, EngineKnobs.FfmpegDir.HostValue);
    }

    [Fact]
    public async Task LocalOnlyCannotStageOrFetch()
    {
        using IDisposable scope = DownloadPermission.LocalOnly();
        using HttpClient http = new(new TruncatedArchive());
        await Assert.ThrowsAsync<DownloadRefusedException>(() =>
            FfmpegInstaller.InstallAsync(Path.Combine(_root, "tools"), http, default));
        Assert.Empty(Directory.EnumerateFileSystemEntries(_root));
    }

    [Fact]
    public async Task TruncatedArchiveIsNeverPublishedAndReleasesLock()
    {
        using HttpClient http = new(new TruncatedArchive());
        if (!FfmpegInstaller.Supported)
        {
            await Assert.ThrowsAsync<PlatformNotSupportedException>(() => FfmpegInstaller.InstallAsync(_root, http, default));
            return;
        }
        string target = Path.Combine(_root, "tools");
        for (int i = 0; i < 2; i++)
            await Assert.ThrowsAsync<InvalidDataException>(() => FfmpegInstaller.InstallAsync(target, http, default));
        Assert.Empty(Directory.EnumerateDirectories(_root));
    }

    [FfmpegFact]
    public async Task PreferCompleteInstallationThenAcceptSplitAndRepairedPair()
    {
        string video = await CopyToolAsync("video", "ffmpeg");
        string probe = await CopyToolAsync("probe", "ffprobe");
        string path = Path.GetDirectoryName(probe)!;
        string configured = Path.GetDirectoryName(video)!;
        FfmpegRuntime.Tools split = await FfmpegRuntime.ResolveLocalAsync(configured, path, null, null,
            () => throw new InvalidOperationException(), null, default);
        Assert.Equal(video, split.Ffmpeg!.Path);
        Assert.Equal(probe, split.Ffprobe!.Path);
        string sibling = await CopyToolAsync("probe", "ffmpeg");
        FfmpegRuntime.Tools complete = await FfmpegRuntime.ResolveLocalAsync(configured, path, null, null, null, null, default);
        Assert.Equal(sibling, complete.Ffmpeg!.Path);
        Assert.Equal(probe, complete.Ffprobe!.Path);
        FfmpegRuntime.Tools hinted = await FfmpegRuntime.ResolveLocalAsync(null, "", null, null, () => sibling, null, default);
        Assert.Equal("host", hinted.Ffmpeg!.Source);
        Assert.Equal(probe, hinted.Ffprobe!.Path);
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            FfmpegRuntime.ResolveLocalAsync(configured, "", null, null, null, null, default));
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            FfmpegRuntime.ResolveLocalAsync(configured, "", probe, null, null, null, default));
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            FfmpegRuntime.ResolveLocalAsync(configured, "", null, null, null, "no_such_encoder", default));
    }

    [FfmpegFact]
    public async Task CancelledStreamReleasesOutput()
    {
        using CancellationTokenSource stop = new();
        string path = Path.Combine(_root, "cancel.mp4");
        FfmpegProcessEncoder encoder = new();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => encoder.EncodeAsync(Frames(), path, 24, stop.Token));
        using FileStream unlocked = File.Open(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);

        async IAsyncEnumerable<Video.VideoFrame> Frames()
        {
            yield return new(0, 64, 64, new byte[64 * 64 * 3]);
            await stop.CancelAsync();
            yield return new(1, 64, 64, new byte[64 * 64 * 3]);
        }
    }

    [Fact]
    public async Task CancellationBeforeDiscoveryNeverInvokesHost()
    {
        using CancellationTokenSource stop = new();
        stop.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => FfmpegRuntime.ResolveAsync(
            hostHint: () => throw new InvalidOperationException(), cancel: stop.Token));
    }

    [FfmpegFact]
    public async Task CorruptInputReportsFailureWithoutServerPathsAndUnlocksFile()
    {
        string path = Path.Combine(_root, "private.mp4");
        await File.WriteAllBytesAsync(path, [1, 2, 3]);
        FfmpegProcessDecoder decoder = new();
        InvalidDataException error = await Assert.ThrowsAsync<InvalidDataException>(() => decoder.ProbeStreamAsync(path));
        Assert.DoesNotContain(path, error.Message);
        using FileStream unlocked = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    [FfmpegFact]
    public async Task StillImageNeedsOnlyProbeAndNoDuration()
    {
        string probe = await CopyToolAsync("probe", "ffprobe");
        FfmpegRuntime.Tools tools = await FfmpegRuntime.ResolveLocalAsync(Path.GetDirectoryName(probe), "",
            null, null, null, null, default, FfmpegRuntime.Operation.Probe);
        Assert.Null(tools.Ffmpeg);
        FrameWriter.WriteFrame(_root, 0, new byte[72], 6, 4);
        FfmpegProcessDecoder decoder = new(ffprobePath: tools.Ffprobe!.Path);
        Assert.Equal((6, 4), await decoder.DimensionsAsync(Path.Combine(_root, "frame_0001.png")));
    }

    private async Task<string> CopyToolAsync(string folder, string name)
    {
        FfmpegRuntime.Operation operation = name == "ffmpeg" ? FfmpegRuntime.Operation.Encode : FfmpegRuntime.Operation.Probe;
        FfmpegRuntime.Tools tools = await FfmpegRuntime.ResolveAsync(operation);
        string source = (tools.Ffmpeg ?? tools.Ffprobe)!.Path;
        string path = Path.Combine(Directory.CreateDirectory(Path.Combine(_root, folder)).FullName, Path.GetFileName(source));
        File.Copy(source, path);
        return path;
    }

    private sealed class TruncatedArchive : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancel) =>
            Task.FromResult(new HttpResponseMessage { Content = new ByteArrayContent([1, 2, 3]) });
    }
}
