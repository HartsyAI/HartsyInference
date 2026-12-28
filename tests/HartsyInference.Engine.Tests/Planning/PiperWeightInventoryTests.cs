using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.Onnx;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Local voice pairs only. No model cache, phonemizer or network is required.</summary>
public sealed class PiperWeightInventoryTests : IDisposable
{
    private readonly DirectoryInfo _repo = Directory.CreateTempSubdirectory("piper-weights-");
    private const string English = "en/en_US/lessac/medium/en_US-lessac-medium";

    [Theory]
    [InlineData("")]
    [InlineData("default")]
    [InlineData("en_US-lessac-medium")]
    [InlineData(English)]
    public void NativeVoiceChargesTheWholeSourceOnceAlongsideOnlyOwnedInitializers(string variant)
    {
        string path = Voice(English);
        byte[] graph = [
            .. Initializer(1, "dec.conv_pre.weight", 2, 8),
            .. Initializer(10, "bias", 3, 6),
            .. Initializer(1, "scale", 0, 4),
            .. Initializer(7, "axes", 1, 8),
            .. Initializer(1, "typed", 1, 4, raw: false),
        ];
        File.WriteAllBytes(path, Field(7, graph));
        AudioLoadProfile profile = Assert.IsType<AudioLoadProfile>(PiperWeightInventory.ReadLocal(_repo.FullName, variant));
        Assert.Equal(18, profile.MaterializedBytes);
        Assert.Equal(new FileInfo(path).Length, profile.SourceBufferBytes);
        Assert.Equal(0, profile.MappedBytes);
        Assert.Equal(0, profile.DevicePeakBytes);
        Assert.Equal(18 + profile.SourceBufferBytes, profile.RequiredHostBytes(cached: false));
        Assert.Equal(0, profile.RequiredHostBytes(cached: true));

        using OnnxWeightLoader loader = new();
        loader.Load(path);
        Dictionary<string, Tensor> owned = loader.GetResolvedTensors();
        Assert.Equal(3, owned.Count);
        Assert.Equal(profile.MaterializedBytes, owned.Values.Sum(static tensor => tensor.OwnedHostBytes));
    }

    [Fact]
    public void ConvertedVoiceAtOriginalOnnxPathUsesOnlyMappedStorage()
    {
        string path = Voice("en/en_US/joe/medium/en_US-joe-medium");
        using Tensor value = new(new TensorShape(2), DType.F32);
        value.AsSpan<float>().Clear();
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["dec.conv_pre.weight"] = value });
        AudioLoadProfile profile = Assert.IsType<AudioLoadProfile>(PiperWeightInventory.ReadLocal(_repo.FullName, "en_US-joe-medium"));
        Assert.Equal(new FileInfo(path).Length, profile.MappedBytes);
        Assert.Equal(0, profile.MaterializedBytes);
        Assert.Equal(0, profile.SourceBufferBytes);
        Assert.Equal(0, profile.DevicePeakBytes);
        using SafeTensorsLoader loader = new();
        loader.Load(path);
        using Tensor mapped = loader.GetTensor("dec.conv_pre.weight");
        Assert.Equal(0, mapped.OwnedHostBytes);
    }

    [Fact]
    public void MissingAndMalformedFilesDoNotCreateOrRepairAnyCacheEntries()
    {
        string absent = Path.Combine(_repo.FullName, "absent");
        Assert.Null(PiperWeightInventory.ReadLocal(absent, ""));
        Assert.False(Directory.Exists(absent));
        string path = Voice(English);
        Assert.Null(PiperWeightInventory.ReadLocal(_repo.FullName, ""));
        foreach (byte[] graph in new byte[][]
        {
            Initializer(1, "bad", 2, 4), Initializer(7, "axes", 1, 8),
            [.. Initializer(1, "twice", 1, 4), .. Initializer(1, "twice", 1, 4)],
        })
        {
            File.WriteAllBytes(path, Field(7, graph));
            Assert.Null(PiperWeightInventory.ReadLocal(_repo.FullName, ""));
        }
        File.WriteAllBytes(path, [0x3a, 0x10, 0x2a]);
        Assert.Null(PiperWeightInventory.ReadLocal(_repo.FullName, ""));
        File.WriteAllBytes(path, Field(7, Initializer(1, "dec.conv_pre.weight", 1, 4)));
        File.Delete(path + ".json");
        Assert.Null(PiperWeightInventory.ReadLocal(_repo.FullName, ""));
        Assert.False(File.Exists(path + ".json"));
    }

    [Theory]
    [InlineData("../voice")]
    [InlineData("en/../../voice")]
    [InlineData("en_US-..-medium")]
    [InlineData("/absolute")]
    [InlineData(@"C:\other\voice")]
    [InlineData(@"..\voice")]
    public void BothPlanningAndLoadingRejectPathsOutsideTheVoiceRepository(string variant)
    {
        Assert.Null(PiperWeightInventory.ReadLocal(_repo.FullName, variant));
        Assert.Throws<ArgumentException>(() => PiperModel.ResolveVoice(variant));
    }

    private string Voice(string stem)
    {
        string path = Path.Combine(_repo.FullName, stem + ".onnx");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path + ".json", "{}");
        return path;
    }

    // Tiny protobuf fields with single-byte tags and sizes. A count of zero means scalar.
    private static byte[] Initializer(byte type, string name, byte count, int length, bool raw = true)
    {
        byte[] dims = count == 0 ? [] : [8, count];
        return Field(5, [.. dims, 16, type, .. Field(8, System.Text.Encoding.UTF8.GetBytes(name)),
            .. Field(raw ? 9 : 4, new byte[length])]);
    }

    private static byte[] Field(int number, byte[] data)
    {
        Assert.InRange(data.Length, 0, 127);
        return [(byte)((number << 3) | 2), (byte)data.Length, .. data];
    }

    public void Dispose() => _repo.Delete(recursive: true);
}
