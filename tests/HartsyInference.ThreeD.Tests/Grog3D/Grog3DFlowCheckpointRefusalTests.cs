using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ThreeD.Models.TrellisV2;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>What <see cref="Trellis2FlowWeights.LoadPickle"/> must refuse, with each file written by <see cref="TorchZipCheckpointWriter"/> from the tiny fixture's tensors so that a
/// deleted check fails a test: a second dict, a tampered or missing or mis-shaped RoPE buffer, a stored buffer in a sparse flow, a missing or mis-shaped weight, a cancelled load.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DFlowCheckpointRefusalTests : IDisposable
{
    private static readonly Trellis2FlowConfig Dense = Grog3DFlowParityTests.Config(true, 2, 2), Sparse = Grog3DFlowParityTests.Config(false, 3, 3);
    private readonly string _folder = Directory.CreateTempSubdirectory("grog3d-flow-pt-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static string FixturePt => Path.Combine(AppContext.BaseDirectory, "Grog3D", "Fixtures", "grog3d_flow_tiny.pt");

    /// <summary>The dense flow's tensors and its complex RoPE buffer, as torch wrote them.</summary>
    private static List<KeyValuePair<string, object>> DenseEntries()
    {
        using PytorchPickleLoader loader = new();
        loader.OpenLazy(FixturePt);
        List<KeyValuePair<string, object>> entries = [];
        foreach (KeyValuePair<string, PytorchTensorDescriptor> d in loader.Descriptors)
        {
            using Tensor t = loader.ReadTensor(d.Key);
            long[] shape = [.. Enumerable.Range(0, t.Shape.Rank).Select(i => t.Shape[i])];
            entries.Add(new(d.Key, d.Key == "rope_phases" ? Rope(shape[..^1], t.AsReadOnlySpan<float>().ToArray()) : new TorchTensorData(shape, t.AsReadOnlySpan<float>().ToArray())));
        }

        return entries;
    }

    private static List<KeyValuePair<string, object>> SparseEntries()
    {
        using Grog3DFixtureFile file = Grog3DFixtureFile.Open("grog3d_flow_tiny.safetensors");
        List<KeyValuePair<string, object>> entries = [];
        foreach (string key in file.Keys.Where(k => k.StartsWith("geo.w.", StringComparison.Ordinal) && !k.Contains("rope_phases", StringComparison.Ordinal)))
        {
            using Tensor t = file.Tensor(key);
            entries.Add(new(key["geo.w.".Length..], new TorchTensorData([.. Enumerable.Range(0, t.Shape.Rank).Select(i => t.Shape[i])], t.AsReadOnlySpan<float>().ToArray())));
        }

        return entries;
    }

    private static TorchTensorData Rope(long[] complexShape, float[] interleaved) => new(complexShape, interleaved, Complex: true);

    private string Save(string name, IReadOnlyList<KeyValuePair<string, object>> root, bool omitStorage = false)
    {
        string path = Path.Combine(_folder, name + ".pt");
        TorchZipCheckpointWriter.Write(path, root, omitStorage);
        return path;
    }

    private static List<KeyValuePair<string, object>> With(List<KeyValuePair<string, object>> entries, string key, object value)
        => [.. entries.Select(e => e.Key == key ? new KeyValuePair<string, object>(key, value) : e)];

    private static string MessageOf(Action action) => Assert.Throws<HartsyInferenceException>(action).Message;

    [Fact]
    public void ARewrittenCopyOfTheFixture_LoadsAsTheFixtureDoes_ForTheDenseAndTheSparseFlow()
    {
        using Trellis2FlowWeights dense = Trellis2FlowWeights.LoadPickle(Save("dense", DenseEntries()), Dense, DType.F32);
        using Trellis2FlowWeights sparse = Trellis2FlowWeights.LoadPickle(Save("sparse", SparseEntries()), Sparse, DType.F32);

        Assert.Equal(90, dense.Tensors.Count);
        Assert.False(sparse.Config.Dense);
    }

    [Fact]
    public void ASecondDictInTheFile_IsRefused()
    {
        List<KeyValuePair<string, object>> root = [new("model", DenseEntries()), new("ema", DenseEntries())];

        string message = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("two-dicts", root), Dense, DType.F32));

        Assert.Contains("plain state dict", message);
    }

    [Fact]
    public void ATamperedRopeBuffer_IsRefused()
    {
        List<KeyValuePair<string, object>> entries = DenseEntries();
        TorchTensorData rope = (TorchTensorData)entries.Single(e => e.Key == "rope_phases").Value;
        float[] values = [.. rope.Values];
        values[100] += 1e-3f;

        string message = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("tampered", With(entries, "rope_phases", rope with { Values = values })), Dense, DType.F32));

        Assert.Contains("differ", message);
    }

    [Fact]
    public void ADenseFileWithoutTheRopeBuffer_IsRefused()
    {
        string message = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("no-rope", [.. DenseEntries().Where(e => e.Key != "rope_phases")]), Dense, DType.F32));

        Assert.Contains("rope_phases", message);
    }

    [Fact]
    public void ARopeBufferWithTheRightElementCountButAnotherShape_IsRefused()
    {
        List<KeyValuePair<string, object>> entries = DenseEntries();
        TorchTensorData rope = (TorchTensorData)entries.Single(e => e.Key == "rope_phases").Value;

        string message = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("swapped", With(entries, "rope_phases", rope with { Shape = [rope.Shape[1], rope.Shape[0]] })), Dense, DType.F32));

        Assert.Contains("rope_phases", message);
    }

    [Fact]
    public void ASparseFileThatStoresARopeBuffer_IsRefused()
    {
        List<KeyValuePair<string, object>> entries = SparseEntries();
        TorchTensorData rope = (TorchTensorData)DenseEntries().Single(e => e.Key == "rope_phases").Value;
        entries.Add(new("rope_phases", rope));

        string message = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("sparse-rope", entries), Sparse, DType.F32));

        Assert.Contains("rope_phases", message);
    }

    [Fact]
    public void AMissingWeight_AndAMisshapenWeight_AreRefusedFromTheTable()
    {
        List<KeyValuePair<string, object>> entries = DenseEntries();
        KeyValuePair<string, object> weight = entries.First(e => e.Key.EndsWith(".weight", StringComparison.Ordinal) && e.Value is TorchTensorData { Shape.Length: 2 });
        TorchTensorData data = (TorchTensorData)weight.Value;

        string missing = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("missing", [.. entries.Where(e => e.Key != weight.Key)]), Dense, DType.F32));
        string wrong = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("misshapen", With(entries, weight.Key, data with { Shape = [data.Shape[1], data.Shape[0]] })), Dense, DType.F32));
        string extra = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("extra", [.. entries, new("blocks.9.mystery", data)]), Dense, DType.F32));

        Assert.Contains(weight.Key, missing);
        Assert.Contains(weight.Key, wrong);
        Assert.Contains("blocks.9.mystery", extra);
    }

    [Fact]
    public void AFileWithoutItsStorage_IsRefusedFromTheTable_ForTheNameAndShapeItNames()
    {
        // every data entry is missing: a reader that only found out while reading would name the storage, not the weight, so this holds only while the table is checked before any read
        List<KeyValuePair<string, object>> entries = DenseEntries();
        KeyValuePair<string, object> weight = entries.First(e => e.Key.EndsWith(".weight", StringComparison.Ordinal) && e.Value is TorchTensorData { Shape.Length: 2 });
        TorchTensorData data = (TorchTensorData)weight.Value;

        string missing = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("nostore-missing", [.. entries.Where(e => e.Key != weight.Key)], omitStorage: true), Dense, DType.F32));
        string wrong = MessageOf(() => Trellis2FlowWeights.LoadPickle(
            Save("nostore-misshapen", With(entries, weight.Key, data with { Shape = [data.Shape[1], data.Shape[0]] }), omitStorage: true), Dense, DType.F32));
        string extra = MessageOf(() => Trellis2FlowWeights.LoadPickle(Save("nostore-extra", [.. entries, new("blocks.9.mystery", data)], omitStorage: true), Dense, DType.F32));

        Assert.Contains(weight.Key, missing);
        Assert.Contains(weight.Key, wrong);
        Assert.Contains("blocks.9.mystery", extra);
    }

    [Fact]
    public void ACancelledToken_StopsTheLoad()
    {
        string path = Save("cancelled", DenseEntries());
        using CancellationTokenSource cancelled = new();
        cancelled.Cancel();

        Assert.Throws<OperationCanceledException>(() => Trellis2FlowWeights.LoadPickle(path, Dense, DType.F32, cancelled.Token));
    }
}
