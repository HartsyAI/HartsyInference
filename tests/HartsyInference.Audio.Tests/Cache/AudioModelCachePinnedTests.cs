using System.Net;
using System.Security.Cryptography;
using System.Text;
using HartsyInference.Audio.Cache;
using HartsyInference.Core.Exceptions;
using Xunit;

namespace HartsyInference.Audio.Tests.Cache;

/// <summary>A pinned file is fetched at its commit, not <c>main</c>, and a download that fails its hash is removed from the cache. The mirror is a
/// local listener reached through <c>HF_ENDPOINT</c>.</summary>
[Collection("HfEndpoint")]
public sealed class AudioModelCachePinnedTests : IDisposable
{
    private readonly HttpListener _listener = new();
    private readonly string _previousEndpoint = Environment.GetEnvironmentVariable("HF_ENDPOINT") ?? string.Empty;
    private readonly List<string> _requested = [];
    private readonly string _repo = "hartsy-test/pinned-" + Guid.NewGuid().ToString("N");
    private readonly string _prefix;
    private byte[] _body = Encoding.UTF8.GetBytes("the file at the pinned commit");

    public AudioModelCachePinnedTests()
    {
        int port;
        using (System.Net.Sockets.TcpListener probe = new(IPAddress.Loopback, 0))
        {
            probe.Start();
            port = ((IPEndPoint)probe.LocalEndpoint).Port;
        }
        _prefix = $"http://127.0.0.1:{port}/";
        _listener.Prefixes.Add(_prefix);
        _listener.Start();
        Environment.SetEnvironmentVariable("HF_ENDPOINT", _prefix.TrimEnd('/'));
        _ = Task.Run(async () =>
        {
            while (_listener.IsListening)
            {
                HttpListenerContext context;
                try
                {
                    context = await _listener.GetContextAsync();
                }
                catch
                {
                    return;
                }
                lock (_requested)
                {
                    _requested.Add(context.Request.Url!.AbsolutePath);
                }
                context.Response.ContentLength64 = _body.Length;
                await context.Response.OutputStream.WriteAsync(_body);
                context.Response.Close();
            }
        });
    }

    public void Dispose()
    {
        _listener.Close();
        Environment.SetEnvironmentVariable("HF_ENDPOINT", string.IsNullOrEmpty(_previousEndpoint) ? null : _previousEndpoint);
        string directory = AudioModelCache.GetRepoDirectory(_repo, "misc");
        if (Directory.Exists(directory))
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static string Sha(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));

    private string[] Requests()
    {
        lock (_requested)
        {
            return [.. _requested];
        }
    }

    [Fact]
    public async Task APinnedFile_IsFetchedAtItsCommit_NotMain()
    {
        const string Commit = "0123456789abcdef0123456789abcdef01234567";
        string path = await AudioModelCache.GetPinnedAsync(_repo, "model.bin", "misc", Commit, Sha(_body));
        Assert.True(File.Exists(path));
        Assert.Equal([$"/{_repo}/resolve/{Commit}/model.bin"], Requests());
    }

    [Fact]
    public async Task ADownloadThatFailsItsHash_IsRemoved_AndTheNextRunFetchesAgain()
    {
        const string Commit = "fedcba9876543210fedcba9876543210fedcba98";
        string wrong = Sha(Encoding.UTF8.GetBytes("some other file"));
        string expectedPath = Path.Combine(AudioModelCache.GetRepoDirectory(_repo, "misc"), "model.bin");

        HartsyInferenceException error = await Assert.ThrowsAsync<HartsyInferenceException>(
            () => AudioModelCache.GetPinnedAsync(_repo, "model.bin", "misc", Commit, wrong));
        Assert.Contains("SHA-256 mismatch", error.Message);
        Assert.False(File.Exists(expectedPath), "the bad file must not stay in the cache");

        // Upstream is right again (or the pin is corrected): the next call downloads and keeps the file.
        string path = await AudioModelCache.GetPinnedAsync(_repo, "model.bin", "misc", Commit, Sha(_body));
        Assert.Equal(expectedPath, path);
        Assert.Equal(2, Requests().Length);
    }

    [Fact]
    public async Task ACachedFileThatFailsItsHash_IsKeptForTheUser_AndTheCallThrows()
    {
        const string Commit = "00112233445566778899aabbccddeeff00112233";
        string path = await AudioModelCache.GetPinnedAsync(_repo, "model.bin", "misc", Commit, Sha(_body));
        string wrong = Sha(Encoding.UTF8.GetBytes("a different pin"));
        await Assert.ThrowsAsync<HartsyInferenceException>(() => AudioModelCache.GetPinnedAsync(_repo, "model.bin", "misc", Commit, wrong));
        Assert.True(File.Exists(path));
        Assert.Single(Requests());
    }
}
