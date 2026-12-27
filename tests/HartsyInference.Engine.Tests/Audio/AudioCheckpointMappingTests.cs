using System.IO.Compression;
using HartsyInference.Audio.Cache;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tests.Duo;
using HartsyInference.Tests;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>Exercise the offline Bark layout with a tiny converted checkpoint and its native PyTorch counterpart.</summary>
[Collection("DownloadPermission")]
public sealed class AudioCheckpointMappingTests : IDisposable
{
    private const string Marker = "semantic.layers.0.layernorm_1.weight";
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("hartsy-audio-map-");

    public void Dispose() => _root.Delete(recursive: true);

    [RealWeightsFact("HARTSY_BARK_STANDIN_BIN", "HARTSY_BARK_VOCAB")]
    [Trait("Category", "Integration")]
    public void InstalledBarkRunnerReleasesItsConvertedCheckpointAfterEachLoad()
    {
        string path = Environment.GetEnvironmentVariable("HARTSY_BARK_STANDIN_BIN")!;
        string vocab = Environment.GetEnvironmentVariable("HARTSY_BARK_VOCAB")!;
        long bytes = new FileInfo(path).Length;
        long baseline = MmapHandle.LiveMappedBytes;
        for (int cycle = 0; cycle < 2; cycle++)
        {
            (IReadOnlyDictionary<string, Tensor> tensors, IDisposable[] loaders) = AudioCheckpoints.LoadRetainedFile(path);
            using (ITtsRunner runner = BarkTtsModel.CreateRunner(vocab, tensors, loaders))
            {
                Assert.Equal(24000, runner.SampleRate);
                Assert.Equal(baseline + bytes, MmapHandle.LiveMappedBytes);
            }
            Assert.Equal(baseline, MmapHandle.LiveMappedBytes);
        }
    }

    private static void WriteSafeTensors(string path)
    {
        using Tensor weight = new(new TensorShape(2), DType.F32);
        weight.AsSpan<float>().Fill(3.5f);
        using Tensor extra = new(new TensorShape(4), DType.F16);
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { [Marker] = weight, ["codec_model.marker"] = extra });
    }

    [Theory]
    [InlineData("model.safetensors")]
    [InlineData("pytorch_model.bin")]
    public async Task InstalledBarkLayoutBorrowsUntilTheRunnerReleasesItsOwners(string name)
    {
        using IDisposable local = DownloadPermission.LocalOnly();
        string repo = $"hartsy-tests/bark-map-{Guid.NewGuid():N}";
        string folder = AudioModelCache.GetRepoDirectory(repo, "tts");
        string path = Path.Combine(folder, name);
        try
        {
            WriteSafeTensors(path);
            (IReadOnlyDictionary<string, Tensor> weights, IDisposable[] owners) =
                await AudioCheckpoints.LoadAsync(repo, "tts", default, ["semantic."]);
            MmapHandle mapping;
            try
            {
                Assert.IsType<SafeTensorsLoader>(Assert.Single(owners));
                Tensor borrowed = Assert.Single(weights).Value;
                Assert.Same(borrowed, weights[Marker]);
                mapping = Assert.Single(MappedFilePages.Of([borrowed])).Mapping;
                Assert.False(mapping.IsDisposed);
                Assert.Equal(3.5f, borrowed.AsReadOnlySpan<float>()[1]);
            }
            finally
            {
                foreach (IDisposable owner in owners) owner.Dispose();
            }
            Assert.True(mapping.IsDisposed);
        }
        finally
        {
            File.Delete(path);
            Directory.Delete(folder);
        }
    }

    [Theory]
    [InlineData("model.pth")]
    [InlineData("weights.pt")]
    [InlineData("pytorch_model.bin")]
    public void OnlyRetainedReadersBorrowConvertedCheckpoints(string name)
    {
        string path = Path.Combine(_root.FullName, name);
        WriteSafeTensors(path);
        (IReadOnlyDictionary<string, Tensor> borrowed, IDisposable[] handles) = AudioCheckpoints.LoadRetainedFile(path);
        using IDisposable retained = Assert.Single(handles);
        (IReadOnlyDictionary<string, Tensor> owned, IDisposable loader) = AudioCheckpoints.LoadFile(path);
        using (loader)
        {
            Assert.True(Assert.IsType<AnyFormatCheckpointLoader>(loader).WasSafeTensors);
            Assert.True(MappedTensorReads.IsMappedView(borrowed[Marker]));
            Assert.False(MappedTensorReads.IsMappedView(owned[Marker]));
            Assert.Equal(borrowed[Marker].AsReadOnlySpan<float>().ToArray(), owned[Marker].AsReadOnlySpan<float>().ToArray());
        }
    }

    [Fact]
    public void GenuineTorchArchiveStillUsesOwnedStorage()
    {
        string path = Path.Combine(_root.FullName, "pytorch_model.bin");
        byte[] state = new PickleBuilder(false).Dict([(b => b.Str(Marker), b => b.Global("torch._utils", "_rebuild_tensor_v2").Tuple(
            x => x.Tuple(y => y.Str("storage"), y => y.Global("torch", "FloatStorage"), y => y.Str("0"),
                y => y.Str("cpu"), y => y.Int(1)).Op((byte)'Q'),
            x => x.Int(0), x => x.Tuple(y => y.Int(1)), x => x.Tuple(y => y.Int(1)), x => x.Bool(false),
            x => x.Global("collections", "OrderedDict").Op((byte)')').Op((byte)'R')).Op((byte)'R'))]).Finish();
        using (ZipArchive archive = ZipFile.Open(path, ZipArchiveMode.Create))
        {
            using (Stream pickle = archive.CreateEntry("archive/data.pkl").Open()) pickle.Write(state);
            using Stream storage = archive.CreateEntry("archive/data/0").Open();
            storage.Write(BitConverter.GetBytes(3.5f));
        }
        (IReadOnlyDictionary<string, Tensor> tensors, IDisposable[] owners) = AudioCheckpoints.LoadRetainedFile(path);
        using IDisposable owner = Assert.Single(owners);
        Assert.False(Assert.IsType<AnyFormatCheckpointLoader>(owner).WasSafeTensors);
        Assert.False(MappedTensorReads.IsMappedView(tensors[Marker]));
        Assert.Equal(3.5f, tensors[Marker].AsReadOnlySpan<float>()[0]);
    }

    [Theory]
    [InlineData("model.safetensors")]
    [InlineData("pytorch_model.bin")]
    public void MissingOrInvalidCheckpointLeavesNoMapping(string name)
    {
        string path = Path.Combine(_root.FullName, name);
        Assert.Throws<FileNotFoundException>(() => AudioCheckpoints.LoadRetainedFile(path));
        File.WriteAllBytes(path, [2, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'{']);
        long baseline = MmapHandle.LiveMappedBytes;
        Assert.Throws<HartsyInferenceException>(() => AudioCheckpoints.LoadRetainedFile(path));
        Assert.Equal(baseline, MmapHandle.LiveMappedBytes);
    }
}
