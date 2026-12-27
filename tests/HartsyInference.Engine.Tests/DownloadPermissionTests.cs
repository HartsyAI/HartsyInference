using System.Net;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Audio.Cache;
using HartsyInference.Audio.Models.Denoise;
using HartsyInference.Engine.Audio.Wake;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.HuggingFace;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests;

/// <summary>Keeps the process-wide refusal of these tests away from tests that download through a fake server.</summary>
[CollectionDefinition("DownloadPermission", DisableParallelization = true)]
public sealed class DownloadPermissionCollection;

/// <summary>A refused download never reaches the network, whichever path the engine fetches through, and leaves nothing on disk.</summary>
[Collection("DownloadPermission")]
public sealed class DownloadPermissionTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "hartsy-download-" + Guid.NewGuid().ToString("N"));
    private readonly CountingHandler _network = new();
    private readonly HttpClient _http;

    public DownloadPermissionTests() => _http = new HttpClient(_network);

    public void Dispose()
    {
        _http.Dispose();
        if (Directory.Exists(_dir)) Directory.Delete(_dir, recursive: true);
    }

    [Fact]
    public async Task ARefusal_StopsEveryDownloadPath_BeforeTheNetwork()
    {
        string target = Path.Combine(_dir, "sub", "file.bin");
        string audioRepo = $"hartsy-tests/none-{Guid.NewGuid():N}";
        using HuggingFaceClient hub = new(token: null, _http);
        using IDisposable refused = DownloadPermission.Refuse("a test says so");

        List<DownloadRefusedException> errors =
        [
            await Assert.ThrowsAsync<DownloadRefusedException>(() => hub.DownloadFileAsync("some/repo", "weights.safetensors", target, null, null, default)),
            await Assert.ThrowsAsync<DownloadRefusedException>(
                () => AssetUrlDownload.DownloadAsync(_http, "https://example.com/weights.bin", "weights", target, null, new string('0', 64), default)),
            await Assert.ThrowsAsync<DownloadRefusedException>(() => AudioFileFetcher.EnsureAsync(_http, "https://example.com/lexicon.json", target, null, default)),
            await Assert.ThrowsAsync<DownloadRefusedException>(() => AudioModelCache.GetAsync(audioRepo, "model.safetensors", "tts")),
        ];

        Assert.All(errors, e => Assert.Contains("a test says so", e.Message));
        Assert.Contains("some/repo/weights.safetensors", errors[0].Message);
        Assert.Contains($"{audioRepo}/model.safetensors", errors[3].Message);
        Assert.Equal(0, _network.Requests);
        Assert.False(Directory.Exists(_dir));
        // Resolving the repo's folder creates it, so it exists either way; an empty one is all a refusal may leave.
        string audioDirectory = AudioModelCache.GetRepoDirectory(audioRepo, "tts");
        Assert.Empty(Directory.EnumerateFileSystemEntries(audioDirectory));
        Directory.Delete(audioDirectory);
    }

    [Fact]
    public async Task SheetSagePrefetchReusesTheMusicCheckpointWhenOffline()
    {
        Assert.Equal("stt", SttCatalog.Resolve("whisper").CacheCategory);
        string repo = $"hartsy-tests/score-{Guid.NewGuid():N}";
        string folder = AudioModelCache.GetRepoDirectory(repo, "music");
        string encoder = Path.Combine(folder, "audio_encoders");
        string checkpoint = Path.Combine(encoder, "sheetsage2_bf16.safetensors");
        try
        {
            Directory.CreateDirectory(encoder);
            await File.WriteAllBytesAsync(checkpoint, [1, 2, 3, 4]);
            using IDisposable offline = DownloadPermission.LocalOnly();
            using InferenceEngine engine = new("cpu");
            ModelSpec spec = new() { Requested = $"sheetsage2:{repo}", Modality = Modality.Transcribe };
            ModelPrefetchResult result = await engine.ModelPrefetch.PrefetchAsync(spec);
            Assert.True(result.Supported);
            string fetched = Assert.Single(result.Files);
            Assert.Equal(checkpoint, Path.GetFullPath(fetched));
            Assert.Equal(fetched, result.PrimaryPath);
        }
        finally
        {
            File.Delete(checkpoint);
            Directory.Delete(encoder);
            Directory.Delete(folder);
        }
    }

    [Fact]
    public void BarkPrefersAPackagedVocabularyWhenPresent()
    {
        string repo = $"hartsy-tests/bark-{Guid.NewGuid():N}";
        string folder = AudioModelCache.GetRepoDirectory(repo, "tts");
        string path = Path.Combine(folder, "vocab.txt");
        try
        {
            using IDisposable local = DownloadPermission.LocalOnly();
            Assert.Equal("google-bert/bert-base-multilingual-cased", BarkTtsModel.VocabularyRepo(repo));
            File.WriteAllText(path, "[PAD]\n[UNK]\n");
            Assert.Equal(repo, BarkTtsModel.VocabularyRepo(repo));
        }
        finally
        {
            File.Delete(path);
            Directory.Delete(folder);
        }
    }

    [Theory]
    [InlineData("model.safetensors")]
    [InlineData("pytorch_model.bin")]
    public async Task TtsPrefetchAndLoadingAgreeOnInstalledBarkWeights(string name)
    {
        string repo = $"hartsy-tests/bark-{Guid.NewGuid():N}";
        string folder = AudioModelCache.GetRepoDirectory(repo, "tts");
        string path = Path.Combine(folder, name);
        try
        {
            using Tensor marker = new(new TensorShape(1), DType.F32);
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["semantic.marker"] = marker });
            using IDisposable local = DownloadPermission.LocalOnly();
            AudioModelFile file = Assert.Single(await AudioCheckpoints.ResolveCheckpointFilesAsync(repo, "tts", default));
            Assert.Equal(new AudioModelFile(name), file);
            (IReadOnlyDictionary<string, Tensor> dict, IDisposable[] loaders) = await AudioCheckpoints.LoadAsync(repo, "tts", default);
            try
            {
                Assert.Contains("semantic.marker", dict.Keys);
            }
            finally
            {
                foreach (IDisposable loader in loaders)
                {
                    loader.Dispose();
                }
            }
        }
        finally
        {
            File.Delete(path);
            Directory.Delete(folder);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task MusicGenUsesTheInstalledCombinedFileOffline(bool hasSafeTensors)
    {
        string repo = $"hartsy-tests/musicgen-medium-{Guid.NewGuid():N}";
        string folder = AudioModelCache.GetRepoDirectory(repo, "music");
        string bin = Path.Combine(folder, "pytorch_model.bin");
        string safe = Path.Combine(folder, "model.safetensors");
        try
        {
            await File.WriteAllBytesAsync(bin, [1]);
            if (hasSafeTensors)
            {
                await File.WriteAllBytesAsync(safe, [2]);
            }
            using IDisposable local = DownloadPermission.LocalOnly();
            Assert.Equal(hasSafeTensors ? safe : bin, await MusicCatalog.ResolveMusicGenCombinedAsync(repo, default));
            Assert.Equal(0, _network.Requests);
        }
        finally
        {
            File.Delete(bin);
            File.Delete(safe);
            Directory.Delete(folder);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Music3PrefetchAndLoadingUseTheSameOfflineComponents(bool indexed)
    {
        string repo = $"hartsy-tests/music3-{Guid.NewGuid():N}";
        string folder = AudioModelCache.GetRepoDirectory(repo, "music");
        try
        {
            using Tensor marker = new(new TensorShape(1), DType.F32);
            foreach (string component in new[] { "condition_encoder", "rvq_depth_decoder", "vocoder", "transformer", "language_model" })
            {
                string directory = Directory.CreateDirectory(Path.Combine(folder, component)).FullName;
                string name = component == "language_model" ? "model.safetensors" : "diffusion_pytorch_model.safetensors";
                if (indexed && component == "language_model")
                {
                    await File.WriteAllTextAsync(Path.Combine(directory, name + ".index.json"),
                        """{"weight_map":{"marker":"weights.safetensors"}}""");
                    name = "weights.safetensors";
                }
                SafeTensorsWriter.Save(Path.Combine(directory, name), new Dictionary<string, Tensor> { ["marker"] = marker });
            }
            using IDisposable offline = DownloadPermission.LocalOnly();
            using InferenceEngine engine = new("cpu");
            ModelSpec spec = new() { Requested = $"minimaxmusic3:{repo}:q4", Modality = Modality.Music };
            await Assert.ThrowsAsync<DownloadRefusedException>(() => engine.ModelPrefetch.PrefetchAsync(spec));
            string tokenizer = Directory.CreateDirectory(Path.Combine(folder, "tokenizer")).FullName;
            await File.WriteAllTextAsync(Path.Combine(tokenizer, "tokenizer.json"), "{}");
            ModelPrefetchResult result = await engine.ModelPrefetch.PrefetchAsync(spec);
            Assert.True(result.Supported);
            Assert.Equal(indexed ? 7 : 6, result.Files.Count);
            Assert.Equal(Path.Combine(folder, "transformer", "diffusion_pytorch_model.safetensors"), Path.GetFullPath(result.PrimaryPath!));
            (IReadOnlyDictionary<string, Tensor> tensors, IDisposable[] loaders) =
                await AudioCheckpoints.LoadSubfolderAsync(repo, "language_model", "music", default);
            try
            {
                Assert.Contains("marker", tensors.Keys);
            }
            finally
            {
                foreach (IDisposable loader in loaders) loader.Dispose();
            }
            ModelSpec local = spec with { LocalPath = result.PrimaryPath };
            Assert.False((await engine.ModelPrefetch.PrefetchAsync(local)).Supported);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public async Task LocalOnlyAllowsLocalFilesAndRejectsRemoteWork()
    {
        string repo = $"hartsy-tests/local-{Guid.NewGuid():N}";
        string folder = AudioModelCache.GetRepoDirectory(repo, "tts");
        string local = Path.Combine(folder, "config.json");
        await File.WriteAllTextAsync(local, "{}");
        try
        {
            using (DownloadPermission.LocalOnly())
            {
                using (DownloadPermission.LocalOnly())
                {
                    Assert.True(await Task.Run(() => DownloadPermission.IsLocalOnly));
                    Task<bool> unrelated;
                    using (ExecutionContext.SuppressFlow())
                        unrelated = Task.Run(() => DownloadPermission.IsLocalOnly);
                    Assert.False(await unrelated);
                }
                Assert.True(DownloadPermission.IsLocalOnly);
                using HuggingFaceClient hub = new(token: null, _http);
                await Assert.ThrowsAsync<DownloadRefusedException>(() => hub.GetModelInfoAsync(repo, default));
                await Assert.ThrowsAsync<DownloadRefusedException>(() => hub.ListModelFilesAsync(repo, default));
                Assert.False(await AudioModelCache.ExistsAsync(repo, "model.bin", "tts"));
                Assert.Equal(local, await AudioModelCache.GetAsync(repo, "config.json", "tts"));
                await Assert.ThrowsAsync<DownloadRefusedException>(() => AudioModelCache.GetAsync(repo, "model.bin", "tts"));
                await Assert.ThrowsAsync<DownloadRefusedException>(() =>
                    AudioFileFetcher.EnsureAsync(_http, "https://example.com/a", Path.Combine(_dir, "a"), null, default));
                Assert.Equal(0, _network.Requests);
            }
            Assert.False(DownloadPermission.IsLocalOnly);
        }
        finally
        {
            File.Delete(local);
            Directory.Delete(folder);
        }
    }

    [Theory]
    [InlineData("safetensors", "safetensors")]
    [InlineData("onnx", "safetensors")]
    [InlineData("safetensors", "onnx")]
    public void WakeBackboneRequiresBothStages(string mel, string embedding)
    {
        string dir = Directory.CreateDirectory(Path.Combine(_dir, "backbone")).FullName;
        File.WriteAllText(Path.Combine(dir, $"melspectrogram.{mel}"), "");
        Assert.False(WakeModelSet.HasBackbone(_dir));
        File.WriteAllText(Path.Combine(dir, $"embedding_model.{embedding}"), "");
        Assert.True(WakeModelSet.HasBackbone(_dir));
    }

    [Fact]
    public void WakeInventoryReflectsFilesWhileStopped()
    {
        Assert.Empty(WakeModelSet.InstalledHeads(_dir));
        Assert.False(WakeModelSet.HasVad(_dir));
        Assert.False(WakeModelSet.HasBackbone(_dir));
        foreach (string dir in new[] { "heads", "backbone", "vad", "denoise" })
            Directory.CreateDirectory(Path.Combine(_dir, dir));
        File.WriteAllText(Path.Combine(_dir, "heads", "alpha.safetensors"), "");
        File.WriteAllText(Path.Combine(_dir, "heads", "alpha.onnx"), "");
        File.WriteAllText(Path.Combine(_dir, "heads", "alpha.json"), "");
        File.WriteAllText(Path.Combine(_dir, "vad", "silero_vad_16k.safetensors"), "");
        File.WriteAllText(Path.Combine(_dir, "backbone", "melspectrogram.onnx"), "");
        Assert.False(WakeModelSet.HasBackbone(_dir));
        File.WriteAllText(Path.Combine(_dir, "backbone", "embedding_model.onnx"), "");
        File.WriteAllText(RnnoiseInstaller.WeightsPath(_dir), "");
        Assert.Equal("alpha", Assert.Single(WakeModelSet.InstalledHeads(_dir)));
        Assert.True(WakeModelSet.HasVad(_dir));
        Assert.True(WakeModelSet.HasBackbone(_dir));
        Assert.True(WakeModelSet.HasDenoiser(_dir, RnnoisePrecision.Float));
        Assert.False(WakeModelSet.HasDenoiser(_dir, RnnoisePrecision.Int8));
        File.WriteAllText(RnnoiseInstaller.Int8TablesPath(_dir), "");
        Assert.True(WakeModelSet.HasDenoiser(_dir, RnnoisePrecision.Int8));
    }

    [Fact]
    public async Task WithoutARefusal_TheDownloadIsMade()
    {
        using HuggingFaceClient hub = new(token: null, _http);

        await Assert.ThrowsAnyAsync<Exception>(() => hub.DownloadFileAsync("some/repo", "weights.safetensors", Path.Combine(_dir, "f"), null, null, default));

        Assert.Equal(1, _network.Requests);
    }

    [Fact]
    public void ScopesNest_AndAGrantEndsWithItsScope()
    {
        using (DownloadPermission.Refuse("outer"))
        {
            Assert.Throws<DownloadRefusedException>(() => DownloadPermission.Demand("a"));
            using (DownloadPermission.Grant())
                DownloadPermission.Demand("b");
            Assert.Contains("outer", Assert.Throws<DownloadRefusedException>(() => DownloadPermission.Demand("c")).Message);
            using (DownloadPermission.Refuse("inner"))
                Assert.Contains("inner", Assert.Throws<DownloadRefusedException>(() => DownloadPermission.Demand("d")).Message);
        }
        DownloadPermission.Demand("e");
    }

    [Fact]
    public async Task TheRefusal_HoldsOnOtherThreads()
    {
        using IDisposable refused = DownloadPermission.Refuse("everywhere");
        Task<Exception?> other;
        using (ExecutionContext.SuppressFlow())
            other = Task.Run(static Exception? () => Record.Exception(static () => DownloadPermission.Demand("x")));

        Assert.IsType<DownloadRefusedException>(await other);
    }

    [Fact]
    public void TheSetting_IsTheAnswer_EitherWay()
    {
        using (KnobProfileScope.Push(KnobProfile.Create("no").With(EngineKnobs.AllowDownloads, false)))
        using (DownloadPermission.Grant())
            Assert.Contains("paths.allowDownloads is off", Assert.Throws<DownloadRefusedException>(() => DownloadPermission.Demand("x")).Message);

        using (KnobProfileScope.Push(KnobProfile.Create("yes").With(EngineKnobs.AllowDownloads, true)))
        using (DownloadPermission.Refuse("no terminal"))
            DownloadPermission.Demand("x");
    }

    private sealed class CountingHandler : HttpMessageHandler
    {
        public int Requests { get; private set; }

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests++;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        }
    }
}
