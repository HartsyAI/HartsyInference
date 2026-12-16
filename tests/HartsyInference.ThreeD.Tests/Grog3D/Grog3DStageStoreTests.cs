using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Pipelines.Requests;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The stage files of a Grog3D run: what they keep, what they refuse, and what a pipeline does with a folder that is not whole.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DStageStoreTests : IDisposable
{
    private readonly string _folder = Path.Combine(Path.GetTempPath(), "grog3d-store-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_folder))
        {
            Directory.Delete(_folder, true);
        }
    }

    [Fact]
    public void ArraysComeBackBitForBit_AndNoTemporaryFileStays()
    {
        Grog3DStageStore store = new(_folder);
        float[] floats = [0f, -0f, 1.5f, float.NaN, float.PositiveInfinity, 1e-30f];
        int[] ints = [0, -1, int.MaxValue, int.MinValue];

        store.Save(Grog3DStageStore.Structure, new Dictionary<string, Array> { ["latent"] = floats, ["cells"] = ints, ["empty"] = Array.Empty<int>() });

        Assert.True(store.Has(Grog3DStageStore.Structure));
        Assert.False(store.Has(Grog3DStageStore.Geometry));
        Dictionary<string, Array> back = store.Load(Grog3DStageStore.Structure);
        Assert.Equal(floats.Select(BitConverter.SingleToInt32Bits), ((float[])back["latent"]).Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(ints, (int[])back["cells"]);
        Assert.Empty((int[])back["empty"]);
        Assert.Empty(Directory.GetFiles(_folder, "*.tmp"));
    }

    [Fact]
    public void ASecondSave_ReplacesTheFirst()
    {
        Grog3DStageStore store = new(_folder);
        store.Save(Grog3DStageStore.Geometry, new Dictionary<string, Array> { ["coords"] = new[] { 1, 2, 3, 4 } });
        store.Save(Grog3DStageStore.Geometry, new Dictionary<string, Array> { ["coords"] = new[] { 9 } });

        Assert.Equal(new[] { 9 }, (int[])store.Load(Grog3DStageStore.Geometry)["coords"]);
    }

    [Fact]
    public void AnArrayOfAnotherType_IsRefused_BeforeAFileExists()
    {
        Grog3DStageStore store = new(_folder);

        Assert.Throws<ArgumentException>(() => store.Save(Grog3DStageStore.Scene, new Dictionary<string, Array> { ["bytes"] = new byte[3] }));
        Assert.False(store.Has(Grog3DStageStore.Scene));
    }

    [Fact]
    public void AMissingStage_AForeignFile_AndACutFile_AreRefusedByName()
    {
        Grog3DStageStore store = new(_folder);
        Assert.Contains("no 'structure' result", Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Structure)).Message);

        File.WriteAllText(store.PathOf(Grog3DStageStore.Scene), "not a stage file at all");
        Assert.Contains("not a Grog3D stage file", Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Scene)).Message);

        store.Save(Grog3DStageStore.Tokens, new Dictionary<string, Array> { ["tokens"] = new float[1000] });
        byte[] whole = File.ReadAllBytes(store.PathOf(Grog3DStageStore.Tokens));
        File.WriteAllBytes(store.PathOf(Grog3DStageStore.Tokens), whole[..(whole.Length - 100)]);
        Assert.Contains("cut short or damaged", Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Tokens)).Message);
    }

    private static Grog3DModelFiles NoFiles() => new()
    {
        Vggt = "missing.pt", StructureFlow = "missing.pt", GeometryFlow = "missing.pt", StructureDecoder = "missing.safetensors", ShapeDecoder = "missing.safetensors",
        Dino = "missing.safetensors",
    };

    [Fact]
    public void ALaterStageWithoutTheSceneMeta_IsRefused_BeforeAnyWeightIsRead()
    {
        Grog3DStageStore store = new(_folder);
        store.Save(Grog3DStageStore.Geometry, new Dictionary<string, Array> { ["coords"] = new[] { 0, 1, 2, 3 } });
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, NoFiles());

        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => pipeline.Reconstruct([], new Grog3DOptions { Store = store }));

        Assert.Contains("meta file", error.Message);
    }

    [Fact]
    public void AStructureWithoutItsScene_IsRefused_BecauseItBelongsToAnotherRun()
    {
        Grog3DStageStore store = new(_folder);
        store.Save(Grog3DStageStore.Structure, new Dictionary<string, Array> { ["cells"] = new[] { 0, 1, 2, 3 } });
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, NoFiles());
        Grog3DPhoto photo = new() { Rgb = new byte[16 * 16 * 3], Width = 16, Height = 16 };

        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => pipeline.Reconstruct([photo], new Grog3DOptions { Store = store }));

        Assert.Contains("another run", error.Message);
    }

    [Fact]
    public void WithoutAStore_NoPhotosAreStillRefused()
    {
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, NoFiles());

        Assert.Throws<ArgumentException>(() => pipeline.Reconstruct([]));
    }
}
