using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Exercise cold admission and replacement without downloading or constructing a runner.</summary>
public sealed class AudioGenSnapshotTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("hartsy-audiogen-");

    public void Dispose() => _root.Delete(recursive: true);

    private string Write(string file, string name = "weight", int rows = 2, int columns = 4, DType? type = null)
    {
        string path = Path.Combine(_root.FullName, file);
        using Tensor tensor = new(new TensorShape(rows, columns), type ?? DType.F32);
        if (tensor.DType == DType.F32) tensor.AsSpan<float>().Fill(3.5f);
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { [name] = tensor });
        return path;
    }

    [Theory]
    [InlineData("state_dict.bin")]
    [InlineData("converted.safetensors")]
    public void EagerSourceOwnsWeightsUntilRunnerRelease(string file)
    {
        string path = Write(file);
        AudioGenInventory.Source admitted = new(path);
        Tensor weight;
        using (LoadScope owner = new())
        {
            weight = Assert.Single(admitted.Open(owner, default)).Value;
            Assert.True(weight.OwnsMemory);
            File.Delete(path);
            Assert.Equal(3.5f, weight.AsReadOnlySpan<float>()[0]);
        }
        Assert.Throws<ObjectDisposedException>(() => weight.AsReadOnlySpan<float>().Length);
    }

    [Theory]
    [InlineData("rename")]
    [InlineData("reshape")]
    [InlineData("retype")]
    public void ChangedTableWithIdenticalStampFailsBeforeCopyAndReleasesEarlierComponent(string change)
    {
        AudioGenInventory.Source decoder = new(Write("state_dict.bin"));
        const string file = "compression_state_dict.bin";
        string path = Write(file);
        AudioGenInventory.Source codec = new(path);
        long bytes = new FileInfo(path).Length;
        DateTime written = File.GetLastWriteTimeUtc(path);
        List<IDisposable> released = [];
        LoadScope.Freed.Value = released.Add;
        Tensor first;
        try
        {
            using LoadScope owner = new();
            first = Assert.Single(decoder.Open(owner, default)).Value;
            if (change == "rename") Write(file, name: "biases");
            else if (change == "reshape") Write(file, rows: 4, columns: 2);
            else Write(file, columns: 8, type: DType.F16);
            File.SetLastWriteTimeUtc(path, written);
            Assert.Equal(bytes, new FileInfo(path).Length);
            Assert.Equal(written, File.GetLastWriteTimeUtc(path));
            InvalidDataException error = Assert.Throws<InvalidDataException>(() => codec.Open(owner, default));
            Assert.Contains("changed after memory planning", error.Message);
        }
        finally
        {
            LoadScope.Freed.Value = null;
        }
        Assert.Single(released);
        Assert.Throws<ObjectDisposedException>(() => first.AsReadOnlySpan<float>().Length);
    }

    [Fact]
    public void ChangedStampWithIdenticalTableRequiresReplanningAndCancellationPrecedesReopen()
    {
        string path = Write("pytorch_model.bin");
        AudioGenInventory.Source admitted = new(path);
        File.SetLastWriteTimeUtc(path, File.GetLastWriteTimeUtc(path).AddMinutes(-1));
        using LoadScope owner = new();
        Assert.Throws<InvalidDataException>(() => admitted.Open(owner, default));
        File.Delete(path);
        Assert.Throws<OperationCanceledException>(() => admitted.Open(owner, new CancellationToken(canceled: true)));
    }
}
