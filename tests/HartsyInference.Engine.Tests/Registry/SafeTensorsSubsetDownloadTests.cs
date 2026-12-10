using System.Buffers.Binary;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.HuggingFace;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>A few named tensors of a large safetensors file fetched by HTTP byte range (<see cref="ModelAsset.Tensors"/>): what is
/// asked of the server, the exact bytes of the file that results, and what is refused. The source is a file in memory behind a
/// stand-in network that honours Range, so nothing is downloaded.</summary>
[Collection("ModelsRootKnob")]
public sealed class SafeTensorsSubsetDownloadTests : IDisposable
{
    private const string SourceUrl = "https://huggingface.co/acme/big-model/resolve/0123abc/model-00001-of-00005.safetensors";
    private static readonly string[] Wanted = ["layers.6.mlp.up.weight", "layers.6.mlp.down.weight"];

    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-subset-" + Guid.NewGuid().ToString("N"));
    private readonly byte[] _source;

    public SafeTensorsSubsetDownloadTests()
    {
        _ = EngineKnobs.ModelsRoot.Value;
        Directory.CreateDirectory(_root);
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
        _source = BuildSource();
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public async Task OnlyTheHeaderAndTheNamedTensorsAreAskedForAndTheFileHoldsThemInTheOrderGiven()
    {
        byte[] expected = ExpectedFile();
        ModelAsset asset = Asset(Sha(expected));
        RangeServer server = new(_source);
        using HuggingFaceClient hf = new(null, new HttpClient(server));

        await ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, onProgress: null, CancellationToken.None);

        string path = ModelDownloader.TargetPath(asset);
        Assert.Equal(expected, File.ReadAllBytes(path));
        Assert.False(File.Exists(path + ".tmp"));
        // Length prefix, header, and one range per tensor: never the 4 MB of filler around them.
        Assert.Equal(4, server.Ranges.Count);
        Assert.All(server.Urls, url => Assert.Equal(SourceUrl, url));
        Assert.Equal(8 + HeaderLength(_source) + 2 * 96, server.BytesServed);

        using CheckpointSource cut = CheckpointSource.Open(path);
        Assert.Equal(Wanted.Order(StringComparer.Ordinal), cut.Weights.Keys.Order(StringComparer.Ordinal));
        using CheckpointSource whole = OpenSource();
        foreach (string name in Wanted)
        {
            Assert.Equal(whole.Weights[name].DType, cut.Weights[name].DType);
            Assert.Equal(whole.Weights[name].Shape, cut.Weights[name].Shape);
            using Tensor want = whole.Weights[name].CastTo(DType.F32);
            using Tensor got = cut.Weights[name].CastTo(DType.F32);
            Assert.True(want.AsReadOnlySpan<float>().SequenceEqual(got.AsReadOnlySpan<float>()));
        }
    }

    /// <summary>The cut-out file's bytes are fixed by the names, their order and the source: a pinned hash depends on this layout.</summary>
    [Fact]
    public void TheCutOutFileHasOneFixedLayout()
    {
        IReadOnlyList<SafeTensorsSubset.Slice> slices =
        [
            new("b.weight", "BF16", [2, 3], 40, 52),
            new("a", "F32", [], 0, 4),
        ];

        byte[] prologue = SafeTensorsSubset.BuildPrologue(slices);

        string header = """{"b.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"a":{"dtype":"F32","shape":[],"data_offsets":[12,16]}}""";
        string padded = header.PadRight((header.Length + 7) / 8 * 8, ' ');
        Assert.Equal((ulong)padded.Length, BinaryPrimitives.ReadUInt64LittleEndian(prologue));
        Assert.Equal(padded, Encoding.UTF8.GetString(prologue.AsSpan(8)));
    }

    [Fact]
    public async Task BytesThatMissThePinnedHashAreDiscarded()
    {
        ModelAsset asset = Asset(new string('0', 64));
        using HuggingFaceClient hf = new(null, new HttpClient(new RangeServer(_source)));

        InvalidOperationException mismatch = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, onProgress: null, CancellationToken.None));

        Assert.Contains("SHA-256 mismatch", mismatch.Message);
        string path = ModelDownloader.TargetPath(asset);
        Assert.False(File.Exists(path));
        Assert.False(File.Exists(path + ".tmp"));
    }

    [Fact]
    public async Task ATensorTheSourceDoesNotHoldIsRefusedByName()
    {
        ModelAsset asset = Asset(new string('0', 64)) with { Tensors = ["layers.6.mlp.up.weight", "layers.99.missing"] };
        using HuggingFaceClient hf = new(null, new HttpClient(new RangeServer(_source)));

        InvalidDataException missing = await Assert.ThrowsAsync<InvalidDataException>(() =>
            ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, onProgress: null, CancellationToken.None));

        Assert.Contains("'layers.99.missing'", missing.Message);
        Assert.False(File.Exists(ModelDownloader.TargetPath(asset)));
    }

    /// <summary>A server that ignores Range answers 200 with the whole file. That is refused at the first request, before the
    /// body is read, instead of pulling gigabytes nobody asked for.</summary>
    [Fact]
    public async Task AServerThatIgnoresTheRangeIsRefused()
    {
        ModelAsset asset = Asset(Sha(ExpectedFile()));
        RangeServer server = new(_source) { HonourRange = false };
        using HuggingFaceClient hf = new(null, new HttpClient(server));

        InvalidDataException refusal = await Assert.ThrowsAsync<InvalidDataException>(() =>
            ModelDownloader.EnsureAsync(hf, asset, allowDownload: true, onProgress: null, CancellationToken.None));

        Assert.Contains("did not answer bytes 0-7", refusal.Message);
        Assert.Single(server.Ranges);
        Assert.False(File.Exists(ModelDownloader.TargetPath(asset)));
    }

    /// <summary>With fetching off, the missing-file message of a cut-out file points at the two ways the engine fetches it. It
    /// does not send the reader to download the source shard, gigabytes that would not be the file anyway.</summary>
    [Fact]
    public async Task AMissingCutOutFileIsNotToBeDownloadedByHand()
    {
        ModelAsset asset = Asset(Sha(ExpectedFile()));
        RangeServer server = new(_source);
        using HuggingFaceClient hf = new(null, new HttpClient(server));

        FileNotFoundException missing = await Assert.ThrowsAsync<FileNotFoundException>(() =>
            ModelDownloader.EnsureAsync(hf, asset, allowDownload: false, onProgress: null, CancellationToken.None));

        Assert.Contains("2 tensor(s) cut out of 'acme/big-model' (model-00001-of-00005.safetensors) by byte range", missing.Message);
        Assert.Contains("'hartsy pull'", missing.Message);
        Assert.Contains("paths.sideModelAutofetch", missing.Message);
        Assert.DoesNotContain("Download it from", missing.Message);
        Assert.Empty(server.Ranges);
    }

    [Fact]
    public async Task ACutOutAssetWithoutAPinnedCommitOrHashIsRefusedBeforeAnyRequest()
    {
        RangeServer server = new(_source);
        using HuggingFaceClient hf = new(null, new HttpClient(server));

        await Assert.ThrowsAsync<InvalidOperationException>(() => ModelDownloader.EnsureAsync(
            hf, Asset(sha256: null), allowDownload: true, onProgress: null, CancellationToken.None));
        await Assert.ThrowsAsync<InvalidOperationException>(() => ModelDownloader.EnsureAsync(
            hf, Asset(new string('0', 64)) with { Revision = null }, allowDownload: true, onProgress: null, CancellationToken.None));

        Assert.Empty(server.Ranges);
    }

    private static ModelAsset Asset(string? sha256) => new()
    {
        Repo = "acme/big-model",
        RepoPath = "model-00001-of-00005.safetensors",
        Revision = "0123abc",
        Tensors = Wanted,
        TargetSubdir = "text_encoders",
        TargetName = "subset-test/layer6-mlp.safetensors",
        Role = "text encoder",
        Sha256 = sha256,
    };

    private static string Sha(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();

    private static int HeaderLength(byte[] file) => (int)BinaryPrimitives.ReadUInt64LittleEndian(file);

    /// <summary>A safetensors file of 4 MB of filler around two small bf16 matrices and a third tensor that is not asked for.</summary>
    private byte[] BuildSource()
    {
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal);
        Random random = new(7);
        void Add(string name, DType dtype, params long[] dims)
        {
            Tensor dense = new(new TensorShape(dims), DType.F32);
            foreach (ref float value in dense.AsSpan<float>()) value = (float)(random.NextDouble() - 0.5);
            if (dtype == DType.F32)
            {
                tensors[name] = dense;
                return;
            }
            tensors[name] = dense.CastTo(dtype);
            dense.Dispose();
        }
        try
        {
            Add("embed.weight", DType.F32, 1024, 512);
            Add("layers.6.mlp.down.weight", DType.BF16, 4, 12);
            Add("layers.6.mlp.gate.weight", DType.BF16, 12, 4);
            Add("layers.6.mlp.up.weight", DType.BF16, 12, 4);
            Add("lm_head.weight", DType.F32, 1024, 512);
            string path = Path.Combine(_root, "source.safetensors");
            SafeTensorsWriter.Save(path, tensors);
            return File.ReadAllBytes(path);
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        }
    }

    private CheckpointSource OpenSource() => CheckpointSource.Open(Path.Combine(_root, "source.safetensors"));

    /// <summary>The file the download must produce, built here from the source's own bytes.</summary>
    private byte[] ExpectedFile()
    {
        int headerLength = HeaderLength(_source);
        IReadOnlyList<SafeTensorsSubset.Slice> slices = SafeTensorsSubset.Plan(_source.AsMemory(8, headerLength), Wanted, "source");
        using MemoryStream file = new();
        file.Write(SafeTensorsSubset.BuildPrologue(slices));
        foreach (SafeTensorsSubset.Slice slice in slices)
            file.Write(_source, 8 + headerLength + (int)slice.SourceBegin, (int)slice.Length);
        return file.ToArray();
    }

    /// <summary>Serves one file, answering a Range request with 206 and that range, and remembers what was asked.</summary>
    private sealed class RangeServer(byte[] file) : HttpMessageHandler
    {
        public bool HonourRange { get; init; } = true;

        public List<(long From, long To)> Ranges { get; } = [];

        public List<string> Urls { get; } = [];

        public long BytesServed { get; private set; }

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            RangeItemHeaderValue range = request.Headers.Range!.Ranges.Single();
            (long from, long to) = (range.From!.Value, range.To!.Value);
            Ranges.Add((from, to));
            Urls.Add(request.RequestUri!.AbsoluteUri);
            if (!HonourRange)
                return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(file) });
            byte[] body = file[(int)from..((int)to + 1)];
            BytesServed += body.Length;
            HttpResponseMessage response = new(HttpStatusCode.PartialContent) { Content = new ByteArrayContent(body) };
            response.Content.Headers.ContentRange = new ContentRangeHeaderValue(from, to, file.Length);
            return Task.FromResult(response);
        }
    }
}
