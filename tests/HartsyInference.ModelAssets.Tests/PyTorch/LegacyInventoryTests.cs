using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.Tests.Duo;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.PyTorch;

public sealed class LegacyInventoryTests : IDisposable
{
    private readonly string _file = Path.GetTempFileName();

    [Fact]
    public void MetadataMatchesPrivateCopiesEvenWhenTwoNamesShareStorage()
    {
        Write(2, 4);
        IReadOnlyDictionary<string, PytorchTensorDescriptor> headers = PytorchPickleLoader.InspectLegacy(_file);
        using PytorchPickleLoader loader = new();
        loader.Load(_file);
        Assert.Equal(2, headers.Count);
        foreach ((string name, Tensor weight) in loader.GetAllTensors())
        {
            Assert.Equal(weight.Shape, headers[name].Shape);
            Assert.Equal(weight.DType, headers[name].DType);
            Assert.Equal(new float[] { 2, 3 }, weight.AsReadOnlySpan<float>().ToArray());
        }
    }

    [Fact]
    public void EagerMetadataParseDoesNotCopyAnUnrelatedStorageTail()
    {
        Write(2, 4);
        using (FileStream file = File.OpenWrite(_file)) file.SetLength(12L << 20);
        using PytorchPickleLoader loader = new();
        long before = GC.GetAllocatedBytesForCurrentThread();
        loader.Load(_file);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.True(allocated < 2L << 20, $"Parsing a tiny table allocated {allocated:N0} bytes.");
        Assert.Equal(2, loader.Descriptors.Count);
    }

    [Theory]
    [InlineData(3, 4)]
    [InlineData(1, 3)]
    public void InvalidStorageFailsForBothInspectionAndMaterialization(int offset, int written)
    {
        Write(offset, written);
        Assert.Throws<EndOfStreamException>(() => PytorchPickleLoader.InspectLegacy(_file));
        using PytorchPickleLoader loader = new();
        Assert.Throws<EndOfStreamException>(() => loader.Load(_file));
    }

    private void Write(int offset, int written)
    {
        using BinaryWriter output = new(File.Create(_file));
        for (int i = 0; i < 3; i++) output.Write(new PickleBuilder(false).None().Finish());
        PickleBuilder data = new(false);
        void Value(PickleBuilder p) => p.Global("torch._utils", "_rebuild_tensor_v2")
            .Tuple(b => b.Tuple(x => x.Str("storage"), x => x.Global("torch", "FloatStorage"),
                    x => x.Str("0"), x => x.Str("cpu"), x => x.Int(4)).Op((byte)'Q'),
                b => b.Int(offset), b => b.Tuple(x => x.Int(2)), b => b.Tuple(x => x.Int(1)), b => b.Bool(false), b => b.None())
            .Op((byte)'R');
        output.Write(data.Dict([(b => b.Str("x"), Value), (b => b.Str("y"), Value)]).Finish());
        output.Write(new PickleBuilder(false).List([b => b.Str("0")]).Finish());
        output.Write(4L);
        for (int i = 0; i < written; i++) output.Write((float)i);
    }

    public void Dispose() => File.Delete(_file);
}
