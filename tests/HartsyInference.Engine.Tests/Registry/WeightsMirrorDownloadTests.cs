using System.Net;
using System.Security.Cryptography;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.HuggingFace;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The mirror-first download of a pickle asset's repack, the URL fetch of a release asset and the presence rules around them, over a temp models root and a stand-in network: nothing is downloaded.</summary>
[Collection("ModelsRootKnob")]
public sealed class WeightsMirrorDownloadTests : IDisposable
{
    private const string Mirror = "https://mirror.example/weights";
    private static readonly byte[] Pickle = [1, 2, 3, 4, 5];
    private static readonly byte[] Repack = [9, 8, 7, 6];

    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-mirror-" + Guid.NewGuid().ToString("N"));

    public WeightsMirrorDownloadTests()
    {
        Directory.CreateDirectory(_root);
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.Hartsy3dPacks);
        KnobStore.Clear(EngineKnobs.PaintUpscaleViews);
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        Directory.Delete(_root, recursive: true);
    }

    private static string Sha(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    private static ModelAsset PickleAsset(bool withUrl = false) => new()
    {
        Repo = "acme/model", RepoPath = "unet/weights.bin", TargetSubdir = "3D/mirror-test", TargetName = "unet/weights.bin", Role = "transformer",
        Sha256 = Sha(Pickle),
        Url = withUrl ? "https://releases.example/acme/weights.bin" : null,
        Repack = new AssetRepack { MirrorPath = "mirror-test/unet/weights.safetensors", Sha256 = Sha(Repack) },
    };

    private static HttpClient Client(StandInNetwork network) => new(network);

    [Theory]
    [InlineData("hunyuan3d-mini", "model.fp16.safetensors", "config.yaml")]
    [InlineData("hunyuan3d-paint", "unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors")]
    [InlineData("unirig", "skeleton/articulation-xl_quantization_256/model.safetensors", "skin/articulation-xl/model.safetensors")]
    public async Task HartsyPackInstallsBothStagesThroughTheProxyWithNoCredentials(string id, string first, string second)
    {
        Guid pack = Guid.NewGuid();
        KnobStore.Set(EngineKnobs.Hartsy3dPacks, $"other={Guid.NewGuid()}, {id}={pack}");
        CatalogEntry entry = ModelCatalog.Find(id)!;
        Assert.Equal(2, entry.Assets.Count);
        StandInNetwork upstream = new(_ => throw new InvalidOperationException("unexpected upstream"));
        using HuggingFaceClient hf = new("hf_secret", new HttpClient(upstream));
        foreach ((ModelAsset asset, string file) in entry.Assets.Zip(new[] { first, second }))
        {
            Assert.Matches("^[0-9a-f]{64}$", asset.Sha256!);
            string proxy = $"https://hartsy.ai/download/{Guid.NewGuid()}?type=model";
            const string storage = "https://storage.hartsy.ai/storage/object";
            StandInNetwork hartsy = new(request => request.RequestUri!.AbsoluteUri switch
            {
                string url when url == $"https://hartsy.ai/download/{pack}/pack/{id}/{file}" => Redirect(proxy),
                string url when url == proxy => Redirect(storage),
                storage => Ok(Repack),
                _ => throw new InvalidOperationException("unexpected route"),
            });
            using HttpClient http = Client(hartsy);
            await ModelDownloader.EnsureAsync(hf, asset with { Sha256 = Sha(Repack) }, true, null, http, Mirror, CancellationToken.None);
            Assert.Equal(Repack, File.ReadAllBytes(Path.Combine(_root, "3D", id, file)));
            Assert.All(hartsy.Authorizations, Assert.Null);
        }
        Assert.Empty(upstream.Requests);
        Assert.Empty(ModelDownloader.MissingAssets(entry));
        ModelSpec spec = ModelResolver.Resolve(id, null, Modality.Mesh);
        Assert.Empty(new MeshAssetService().MissingAssets(spec));
        if (id == "unirig")
            Assert.Equal(Path.Combine(_root, "3D", id), spec.LocalPath);
    }

    [Theory]
    [InlineData("skeleton/articulation-xl_quantization_256/model.ckpt", "skin/articulation-xl/model.ckpt")]
    [InlineData("skeleton.safetensors", "skin.safetensors")]
    public void UniRigRemainsManualByDefaultAndAcceptsExistingCheckpointsInPackMode(string skeleton, string skin)
    {
        Assert.False(Hartsy3dPacks.Enabled);
        Assert.Empty(ModelCatalog.Find("unirig")!.Assets);
        KnobStore.Set(EngineKnobs.Hartsy3dPacks, $"unirig={Guid.NewGuid()}");
        CatalogEntry entry = ModelCatalog.Find("unirig")!;
        foreach (string file in new[] { skeleton, skin })
        {
            string legacy = Path.Combine(_root, "3D", "unirig", file);
            Directory.CreateDirectory(Path.GetDirectoryName(legacy)!);
            File.WriteAllBytes(legacy, Pickle);
        }
        Assert.Empty(ModelDownloader.MissingAssets(entry));
        ModelSpec spec = ModelResolver.Resolve("unirig", null, Modality.Mesh);
        Assert.Equal(Path.Combine(_root, "3D", "unirig"), spec.LocalPath);
        Assert.Empty(new MeshAssetService().MissingAssets(spec));
    }

    [Fact]
    public void Trellis2OffersBothOptionalTextureFlowsWithTheirConfigsAndSharedDecoderThroughThePack()
    {
        Guid pack = Guid.NewGuid();
        KnobStore.Set(EngineKnobs.Hartsy3dPacks, $"trellis2={pack}");
        ModelSpec spec = ModelResolver.Resolve("trellis2", null, Modality.Mesh);
        ModelAsset[] texture = [.. new MeshAssetService().MissingAssets(spec).Where(a => a.Role.StartsWith("texture "))];
        Assert.Equal(5, texture.Length);
        Assert.All(texture, asset =>
        {
            Assert.True(MeshAssetService.IsOptional(asset));
            Assert.Matches("^[0-9a-f]{64}$", asset.Sha256!);
            Assert.Equal("ckpts/" + asset.FileName, asset.RepoPath);
            Assert.Equal($"https://hartsy.ai/download/{pack}/pack/trellis2/{asset.FileName}", Hartsy3dPacks.Url(asset));
        });
        Assert.Equal("580401269059a339b8318ab9ced459a13ba63391721c83a6c383198c29e77686",
            Assert.Single(texture, a => a.FileName.EndsWith("1024_bf16.safetensors")).Sha256);
    }

    [Fact]
    public void Paint21UsesThePinnedRepacksAndKeepsItsOtherFilesInTheSamePack()
    {
        Guid pack = Guid.NewGuid();
        KnobStore.Set(EngineKnobs.Hartsy3dPacks, $"hunyuan3d-paint21={pack}");
        string prefix = $"https://hartsy.ai/download/{pack}/pack/hunyuan3d-paint21/";
        string[] members = ["unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
            "dino/model.safetensors", "RealESRGAN_x4plus.pth"];
        CatalogEntry paint = ModelCatalog.Find("hunyuan3d-paint21")!;
        Assert.Equal(members.Select(file => prefix + file), paint.Assets.Select(Hartsy3dPacks.Url));
        KnobStore.Set(EngineKnobs.PaintUpscaleViews, false);
        Assert.Equal(paint.Assets.Take(3), ModelDownloader.MissingAssets(paint));
        Assert.Equal(paint.Assets.Take(3), new MeshAssetService().MissingAssets(ModelResolver.Resolve(paint.Id, null, Modality.Mesh)));
        Assert.Throws<InvalidOperationException>(() => Hartsy3dPacks.Url(ModelCatalog.Find("rmbg")!.Assets.Single()));
        Assert.Throws<InvalidOperationException>(() =>
            Hartsy3dPacks.Url(ModelCatalog.Find("trellis2")!.Assets.First(a => a.TargetSubdir == "Vision/Dinov3")));
        Assert.Null(Hartsy3dPacks.Url(PickleAsset() with { TargetSubdir = "Audio/example" }));
    }

    [Theory]
    [InlineData("missing")]
    [InlineData("invalid")]
    [InlineData("404")]
    [InlineData("hash")]
    [InlineData("redirect")]
    [InlineData("cancel")]
    [InlineData("offline")]
    public async Task HartsyPackFailureCannotFallBackToAMirrorReleaseUrlOrUpstream(string failure)
    {
        string mapping = failure switch
        {
            "missing" => $"other={Guid.NewGuid()}",
            "invalid" => "mirror-test=https://example.invalid",
            _ => $"mirror-test={Guid.NewGuid()}",
        };
        KnobStore.Set(EngineKnobs.Hartsy3dPacks, mapping);
        ModelAsset asset = PickleAsset(withUrl: true);
        StandInNetwork upstream = new(_ => Ok(Pickle));
        using HuggingFaceClient hf = new("hf_secret", new HttpClient(upstream));
        StandInNetwork hartsy = new(_ => failure switch
        {
            "404" => new HttpResponseMessage(HttpStatusCode.NotFound),
            "redirect" => Redirect("https://hartsy.ai.example.invalid/download"),
            "cancel" => throw new OperationCanceledException(),
            _ => Ok(Pickle), // Downstream source bytes have the wrong hash for the required repack.
        });
        using HttpClient http = Client(hartsy);
        Task Install() => ModelDownloader.EnsureAsync(hf, asset, failure != "offline", null, http, Mirror, CancellationToken.None);
        if (failure == "cancel")
            await Assert.ThrowsAnyAsync<OperationCanceledException>(Install);
        else if (failure == "offline")
            await Assert.ThrowsAsync<FileNotFoundException>(Install);
        else if (failure is "redirect" or "404")
            await Assert.ThrowsAsync<HttpRequestException>(Install);
        else
            await Assert.ThrowsAsync<InvalidOperationException>(Install);
        Assert.Empty(upstream.Requests);
        Assert.Equal(failure is "missing" or "invalid" or "offline" ? 0 : 1, hartsy.Requests.Count);
        Assert.All(hartsy.Requests, request => Assert.Equal("hartsy.ai", request.Host));
        Assert.Empty(Directory.EnumerateFiles(_root, "*", SearchOption.AllDirectories));
    }

    private static HttpResponseMessage Redirect(string url) => new(HttpStatusCode.Redirect) { Headers = { Location = new Uri(url) } };

    [Fact]
    public async Task AMirrorRepackIsFetchedFirstAndSavedBesideThePickleWithoutTouchingUpstream()
    {
        ModelAsset asset = PickleAsset();
        StandInNetwork network = new(request => request.RequestUri!.AbsoluteUri == $"{Mirror}/mirror-test/unet/weights.safetensors" ? Ok(Repack) : throw new InvalidOperationException("unexpected " + request.RequestUri));
        using HuggingFaceClient hf = new("hf_secret", new HttpClient(new StandInNetwork(_ => throw new InvalidOperationException("Hugging Face must not be asked"))));

        await ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(network), Mirror + "/", CancellationToken.None);

        string repacked = ModelDownloader.RepackedTargetPath(asset);
        Assert.Equal(Path.Combine(_root, "3D", "mirror-test", "unet", "weights.safetensors"), Path.GetFullPath(repacked));
        Assert.Equal(Repack, File.ReadAllBytes(repacked));
        Assert.False(File.Exists(ModelDownloader.TargetPath(asset)));
        Assert.Single(network.Requests);
        Assert.Empty(ModelDownloader.MissingAssets(new CatalogEntry { Id = "t", Modality = Modality.Mesh, DisplayName = "t", Architecture = "t", Status = ModelStatus.Structural, Assets = [asset] }));
    }

    [Fact]
    public async Task AnInstallThatHoldsOnlyTheRepackOfThePrimaryResolvesToTheRepackNotToAPathThatDoesNotExist()
    {
        ModelAsset asset = PickleAsset();
        CatalogEntry entry = new() { Id = "t", Modality = Modality.Mesh, DisplayName = "t", Architecture = "t", Status = ModelStatus.Structural, Assets = [asset] };
        Assert.Equal(ModelDownloader.TargetPath(asset), ModelDownloader.PrimaryLocalPath(entry));
        using HuggingFaceClient hf = new(null, new HttpClient(new StandInNetwork(_ => throw new InvalidOperationException("Hugging Face must not be asked"))));

        await ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(new StandInNetwork(_ => Ok(Repack))), Mirror, CancellationToken.None);

        string primary = ModelDownloader.PrimaryLocalPath(entry)!;
        Assert.True(File.Exists(primary));
        Assert.EndsWith("weights.safetensors", primary, StringComparison.Ordinal);
    }

    [Fact]
    public void TheResolverPointsAtTheRepackOfTheCatalogPrimaryWhenOnlyTheRepackIsInstalled()
    {
        CatalogEntry entry = ModelCatalog.Find("hunyuan3d-paint21")!;
        ModelAsset primary = ModelDownloader.PrimaryAsset(entry)!;
        string repack = ModelDownloader.RepackedTargetPath(primary);
        Directory.CreateDirectory(Path.GetDirectoryName(repack)!);
        File.WriteAllBytes(repack, Repack);

        ModelSpec spec = ModelResolver.Resolve("hunyuan3d-paint21", null, Modality.Mesh);

        Assert.Equal(Path.GetFullPath(repack), Path.GetFullPath(spec.LocalPath!));
        Assert.Equal(Path.GetFullPath(repack), Path.GetFullPath(ModelDownloader.PrimaryLocalPath(entry)!));
    }

    [Fact]
    public async Task AMirrorThatServesTheWrongBytesFallsBackToUpstreamAndLeavesNoPartialFile()
    {
        ModelAsset asset = PickleAsset(withUrl: true);
        StandInNetwork network = new(request => request.RequestUri!.Host == "mirror.example" ? Ok([0, 0, 0]) : Ok(Pickle));
        using HuggingFaceClient hf = new(null, new HttpClient(new StandInNetwork(_ => throw new InvalidOperationException("not used for a URL asset"))));

        await ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(network), Mirror, CancellationToken.None);

        Assert.Equal(Pickle, File.ReadAllBytes(ModelDownloader.TargetPath(asset)));
        Assert.False(File.Exists(ModelDownloader.RepackedTargetPath(asset)));
        Assert.Empty(Directory.EnumerateFiles(_root, "*.tmp", SearchOption.AllDirectories));
        Assert.Equal(["mirror.example", "releases.example"], network.Requests.Select(r => r.Host));
    }

    [Fact]
    public async Task AMirrorThatDoesNotAnswerFallsBackToHuggingFaceWithItsToken()
    {
        ModelAsset asset = PickleAsset();
        StandInNetwork mirror = new(_ => new HttpResponseMessage(HttpStatusCode.NotFound));
        StandInNetwork huggingFace = new(request => request.RequestUri!.AbsolutePath == "/acme/model/resolve/main/unet/weights.bin" ? Ok(Pickle) : new HttpResponseMessage(HttpStatusCode.NotFound));
        using HuggingFaceClient hf = new("hf_secret", new HttpClient(huggingFace));

        await ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(mirror), Mirror, CancellationToken.None);

        Assert.Equal(Pickle, File.ReadAllBytes(ModelDownloader.TargetPath(asset)));
        Assert.Equal("Bearer", huggingFace.Authorizations.Single()?.Scheme);
        Assert.Null(mirror.Authorizations.Single());
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("http://mirror.example/weights")]
    [InlineData("not a url")]
    public async Task WithoutAnHttpsMirrorTheMirrorIsNeverAsked(string? mirrorBase)
    {
        ModelAsset asset = PickleAsset();
        StandInNetwork mirror = new(_ => throw new InvalidOperationException("the mirror must not be asked"));
        StandInNetwork huggingFace = new(_ => Ok(Pickle));
        using HuggingFaceClient hf = new(null, new HttpClient(huggingFace));

        await ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(mirror), mirrorBase, CancellationToken.None);

        Assert.Empty(mirror.Requests);
        Assert.Equal(Pickle, File.ReadAllBytes(ModelDownloader.TargetPath(asset)));
    }

    [Fact]
    public async Task ARepackAlreadyOnDiskSatisfiesTheAssetAndNothingIsFetched()
    {
        ModelAsset asset = PickleAsset();
        Directory.CreateDirectory(Path.GetDirectoryName(ModelDownloader.RepackedTargetPath(asset))!);
        File.WriteAllBytes(ModelDownloader.RepackedTargetPath(asset), Repack);
        StandInNetwork network = new(_ => throw new InvalidOperationException("nothing may be fetched"));
        using HuggingFaceClient hf = new(null, new HttpClient(network));

        await ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(network), Mirror, CancellationToken.None);

        Assert.Empty(network.Requests);
        Assert.Equal(ModelDownloader.RepackedTargetPath(asset), ModelDownloader.FindRepacked(asset));
    }

    [Fact]
    public async Task AReleaseAssetIsFetchedFromItsUrlWithoutTheHuggingFaceTokenAndCheckedAgainstItsHash()
    {
        ModelAsset asset = PickleAsset(withUrl: true) with { Repack = null };
        StandInNetwork wrong = new(_ => Ok([0, 0]));
        using HuggingFaceClient hf = new("hf_secret", new HttpClient(new StandInNetwork(_ => throw new InvalidOperationException("Hugging Face must not be asked"))));

        InvalidOperationException mismatch = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(wrong), null, CancellationToken.None));

        Assert.Contains("SHA-256 mismatch", mismatch.Message, StringComparison.Ordinal);
        Assert.False(File.Exists(ModelDownloader.TargetPath(asset)));
        Assert.Empty(Directory.EnumerateFiles(_root, "*.tmp", SearchOption.AllDirectories));

        StandInNetwork right = new(_ => Ok(Pickle));
        await ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(right), null, CancellationToken.None);

        Assert.Equal(Pickle, File.ReadAllBytes(ModelDownloader.TargetPath(asset)));
        Assert.Null(right.Authorizations.Single());
    }

    [Fact]
    public async Task AUrlDownloadWithoutAPinnedHashIsRefused()
    {
        ModelAsset asset = PickleAsset(withUrl: true) with { Repack = null, Sha256 = null };
        using HuggingFaceClient hf = new(null, new HttpClient(new StandInNetwork(_ => Ok(Pickle))));

        await Assert.ThrowsAsync<ArgumentException>(() =>
            ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, null, Client(new StandInNetwork(_ => Ok(Pickle))), null, CancellationToken.None));
        Assert.False(File.Exists(ModelDownloader.TargetPath(asset)));
    }

    [Fact]
    public async Task WithDownloadsOffAMissingAssetIsAnErrorEvenWhenAMirrorIsConfigured()
    {
        ModelAsset asset = PickleAsset();
        StandInNetwork network = new(_ => throw new InvalidOperationException("no network"));
        using HuggingFaceClient hf = new(null, new HttpClient(network));

        await Assert.ThrowsAsync<FileNotFoundException>(() =>
            ModelDownloader.EnsureAsync(hf, asset, allowDownload: false, null, Client(network), Mirror, CancellationToken.None));
        Assert.Empty(network.Requests);
    }

    [Theory]
    [InlineData("https://mirror.example/weights", "mirror-test/unet/weights.safetensors", "https://mirror.example/weights/mirror-test/unet/weights.safetensors")]
    [InlineData("https://mirror.example/weights/", "a b/c.safetensors", "https://mirror.example/weights/a%20b/c.safetensors")]
    [InlineData("https://mirror.example", "x.safetensors", "https://mirror.example/x.safetensors")]
    [InlineData("http://mirror.example", "x.safetensors", null)]
    [InlineData("http://localhost:8080/w", "x.safetensors", "http://localhost:8080/w/x.safetensors")]
    [InlineData("http://127.0.0.1:8080", "x.safetensors", "http://127.0.0.1:8080/x.safetensors")]
    [InlineData("ftp://localhost/w", "x.safetensors", null)]
    [InlineData("https://mirror.example/w?sig=abc", "x.safetensors", null)]
    [InlineData("https://mirror.example/w#frag", "x.safetensors", null)]
    [InlineData("https://mirror.example", "../x.safetensors", null)]
    [InlineData("https://mirror.example", "a//x.safetensors", null)]
    [InlineData("https://mirror.example", "a\\x.safetensors", null)]
    [InlineData("  ", "x.safetensors", null)]
    public void TheMirrorUrlIsBuiltOnlyFromAnHttpsBaseAndAPathThatStaysInsideIt(string baseUrl, string mirrorPath, string? expected)
    {
        ModelAsset asset = PickleAsset() with { Repack = new AssetRepack { MirrorPath = mirrorPath, Sha256 = Sha(Repack) } };

        Assert.Equal(expected, AssetUrlDownload.MirrorUrl(asset, baseUrl));
    }

    [Fact]
    public void AnAssetWithNoRepackHasNoMirrorUrlAndTheKnobIsOffByDefault()
    {
        Assert.Null(AssetUrlDownload.MirrorUrl(PickleAsset() with { Repack = null }, Mirror));
        Assert.True(string.IsNullOrEmpty(EngineKnobs.WeightsMirrorUrl.Default));
    }

    [Fact]
    public void EveryCatalogUrlIsHttpsAndPinnedAndEveryRepackIsAHashedSafetensorsBesideAPickle()
    {
        System.Text.RegularExpressions.Regex hash = new("^[0-9a-f]{64}$");
        string[] pickles = [".bin", ".pth", ".pt", ".ckpt"];
        ModelAsset[] assets = [.. ModelCatalog.All.SelectMany(e => e.Assets.Select(a => a))];

        Assert.All(assets.Where(a => a.Url is not null), a =>
        {
            Assert.StartsWith("https://", a.Url, StringComparison.Ordinal);
            Assert.Matches(hash, a.Sha256 ?? string.Empty);
        });
        IEnumerable<ModelAsset> repacked = assets.Where(a => a.Repack is not null);
        Assert.NotEmpty(repacked);
        Assert.All(repacked, a =>
        {
            Assert.Contains(Path.GetExtension(a.FileName), pickles);
            Assert.Matches(hash, a.Repack!.Sha256);
            Assert.Matches(hash, a.Sha256 ?? string.Empty);
            Assert.NotEqual(a.Sha256, a.Repack.Sha256);
            // The mirror path is <catalog folder name>/<file name with .safetensors>, the layout the staging tool writes.
            string folder = a.TargetSubdir[(a.TargetSubdir.LastIndexOf('/') + 1)..];
            Assert.Equal($"{folder}/{Path.ChangeExtension(a.FileName, ".safetensors")}".Replace('\\', '/'), a.Repack.MirrorPath);
            Assert.NotNull(AssetUrlDownload.MirrorUrl(a, "https://mirror.example"));
        });
    }

    private static HttpResponseMessage Ok(byte[] body) => new(HttpStatusCode.OK) { Content = new ByteArrayContent(body) };

    /// <summary>A network that answers from a function and remembers who asked, with which credentials.</summary>
    private sealed class StandInNetwork(Func<HttpRequestMessage, HttpResponseMessage> answer) : HttpMessageHandler
    {
        public List<Uri> Requests { get; } = [];

        public List<System.Net.Http.Headers.AuthenticationHeaderValue?> Authorizations { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests.Add(request.RequestUri!);
            Authorizations.Add(request.Headers.Authorization);
            return Task.FromResult(answer(request));
        }
    }
}
