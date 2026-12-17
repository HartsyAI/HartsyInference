using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.ThreeD.Pipelines.Requests;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The stage files of a Grog3D run: what they keep, what they refuse, and what the pipeline does with a folder made by another run.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DStageStoreTests : IDisposable
{
    private readonly string _folder = Path.Combine(Path.GetTempPath(), "grog3d-store-" + Guid.NewGuid().ToString("N"));
    private readonly string _weights = Path.Combine(Path.GetTempPath(), "grog3d-weights-" + Guid.NewGuid().ToString("N"));

    public Grog3DStageStoreTests()
    {
        Directory.CreateDirectory(_weights);
    }

    public void Dispose()
    {
        foreach (string folder in new[] { _folder, _weights })
        {
            if (Directory.Exists(folder))
            {
                Directory.Delete(folder, true);
            }
        }
    }

    private static Grog3DStageKey Key(string settings = "run a") => new(settings.GetHashCode().ToString("X8", System.Globalization.CultureInfo.InvariantCulture) + settings, settings);

    private Grog3DModelFiles Files(int size = 400)
    {
        string Make(string name)
        {
            string path = Path.Combine(_weights, name);
            File.WriteAllBytes(path, new byte[size]);
            return path;
        }

        return new Grog3DModelFiles
        {
            Vggt = Make("vggt.pt"), StructureFlow = Make("ss.pt"), GeometryFlow = Make("geo.pt"), StructureDecoder = Make("ss_dec.safetensors"),
            ShapeDecoder = Make("shape.safetensors"), Dino = Make("dino.safetensors"),
        };
    }

    private static Grog3DPhoto Photo(byte fill, int size = 16)
    {
        byte[] rgb = new byte[size * size * 3];
        Array.Fill(rgb, fill);
        return new Grog3DPhoto { Rgb = rgb, Width = size, Height = size };
    }

    [Fact]
    public void ArraysComeBackBitForBit_AndNoStagingFileStays()
    {
        Grog3DStageStore store = new(_folder);
        float[] floats = [0f, -0f, 1.5f, float.NaN, float.PositiveInfinity, 1e-30f];
        int[] ints = [0, -1, int.MaxValue, int.MinValue];

        store.Save(Grog3DStageStore.Structure, new Dictionary<string, Array> { ["latent"] = floats, ["cells"] = ints }, Key());

        Assert.True(store.Has(Grog3DStageStore.Structure));
        Assert.False(store.Has(Grog3DStageStore.Geometry));
        Dictionary<string, Array> back = store.Load(Grog3DStageStore.Structure, Key());
        Assert.Equal(floats.Select(BitConverter.SingleToInt32Bits), ((float[])back["latent"]).Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(ints, (int[])back["cells"]);
        Assert.Equal([store.PathOf(Grog3DStageStore.Structure)], Directory.GetFiles(_folder));
    }

    [Fact]
    public void AnEmptyArray_IsRefused_AndLeavesNoFile()
    {
        Grog3DStageStore store = new(_folder);

        Assert.Throws<ArgumentException>(() => store.Save(Grog3DStageStore.Structure, new Dictionary<string, Array> { ["cells"] = Array.Empty<int>() }, Key()));
        Assert.Empty(Directory.GetFiles(_folder));
    }

    [Fact]
    public void ASecondSave_ReplacesTheFirst()
    {
        Grog3DStageStore store = new(_folder);
        store.Save(Grog3DStageStore.Geometry, new Dictionary<string, Array> { ["coords"] = new[] { 1, 2, 3, 4 } }, Key());
        store.Save(Grog3DStageStore.Geometry, new Dictionary<string, Array> { ["coords"] = new[] { 9 } }, Key());

        Assert.Equal(new[] { 9 }, (int[])store.Load(Grog3DStageStore.Geometry, Key())["coords"]);
    }

    [Fact]
    public void AnArrayOfAnotherType_IsRefused_AndLeavesNoFile()
    {
        Grog3DStageStore store = new(_folder);

        Assert.Throws<ArgumentException>(() => store.Save(Grog3DStageStore.Scene, new Dictionary<string, Array> { ["bytes"] = new byte[3] }, Key()));
        Assert.False(store.Has(Grog3DStageStore.Scene));
        Assert.Empty(Directory.GetFiles(_folder));
    }

    [Fact]
    public void AFailedSave_LeavesNeitherTheNewFileNorAStagingFile_AndKeepsTheOldOne()
    {
        Grog3DStageStore store = new(_folder);
        store.Save(Grog3DStageStore.Tokens, new Dictionary<string, Array> { ["tokens"] = new[] { 1f, 2f } }, Key());

        Assert.Throws<ArgumentException>(() => store.Save(Grog3DStageStore.Tokens, new Dictionary<string, Array> { ["a"] = new[] { 3f }, ["bad"] = new byte[2] }, Key()));

        Assert.Equal(new[] { 1f, 2f }, (float[])store.Load(Grog3DStageStore.Tokens, Key())["tokens"]);
        Assert.Single(Directory.GetFiles(_folder));
    }

    [Fact]
    public void AMissingStage_AForeignFile_AndACutFile_AreRefusedByName()
    {
        Grog3DStageStore store = new(_folder);
        Assert.Contains("no 'structure' result", Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Structure, Key())).Message);

        File.WriteAllText(store.PathOf(Grog3DStageStore.Scene), "not a stage file at all");
        Assert.Contains("not a whole Grog3D stage file", Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Scene, Key())).Message);

        store.Save(Grog3DStageStore.Tokens, new Dictionary<string, Array> { ["tokens"] = new float[1000] }, Key());
        byte[] whole = File.ReadAllBytes(store.PathOf(Grog3DStageStore.Tokens));
        File.WriteAllBytes(store.PathOf(Grog3DStageStore.Tokens), whole[..(whole.Length - 100)]);
        Assert.Contains("Grog3D stage file", Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Tokens, Key())).Message);
    }

    [Fact]
    public void AFileCutInsideTheHeader_AndOneWithAHugeHeaderLength_AreRefusedAsHartsyErrors()
    {
        Grog3DStageStore store = new(_folder);
        store.Save(Grog3DStageStore.Structure, new Dictionary<string, Array> { ["cells"] = new[] { 1, 2, 3, 4 } }, Key());
        byte[] whole = File.ReadAllBytes(store.PathOf(Grog3DStageStore.Structure));

        foreach (int keep in new[] { 3, 8, 20 })
        {
            File.WriteAllBytes(store.PathOf(Grog3DStageStore.Structure), whole[..keep]);
            Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Structure, Key()));
        }

        byte[] huge = (byte[])whole.Clone();
        BitConverter.GetBytes(long.MaxValue / 2).CopyTo(huge, 0);
        File.WriteAllBytes(store.PathOf(Grog3DStageStore.Structure), huge);
        Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Structure, Key()));
    }

    [Fact]
    public void AFileOfAnotherRun_IsRefused_AndTheMessageNamesBothSettings()
    {
        Grog3DStageStore store = new(_folder);
        store.Save(Grog3DStageStore.Structure, new Dictionary<string, Array> { ["cells"] = new[] { 1, 2, 3, 4 } }, Key("seed 1"));

        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => store.Load(Grog3DStageStore.Structure, Key("seed 2")));

        Assert.Contains("another run", error.Message);
        Assert.Contains("seed 1", error.Message);
        Assert.Contains("seed 2", error.Message);
        Assert.Throws<HartsyInferenceException>(() => store.Check(Grog3DStageStore.Structure, Key("seed 2")));
        store.Check(Grog3DStageStore.Structure, Key("seed 1"));
    }

    [Fact]
    public void SceneAndGeometry_ComeBackAsTheyWereSaved()
    {
        Grog3DStageStore store = new(_folder);
        Grog3DStageKey key = Key("scene");
        PaddedCube cube = new(-0.25f, 0.5f, -1f, 2.5f);
        Grog3DPackedPoints structure = new([1f, 2f, 3f, 4f], [2, 0, 1]), geometry = new([5f, 6f], [1, 1]);
        Grog3DScenePoints points = new(cube, structure, geometry, 123);
        using Tensor tokens = new(new TensorShape(2, 3, 4), DType.F32);
        for (int i = 0; i < 24; i++)
        {
            tokens.AsSpan<float>()[i] = i * 0.5f;
        }

        float[] camera = new float[2 * 1024];
        camera[7] = 3f;
        store.SaveScene(key, new Grog3DSceneMeta(cube, 2, 123), points, camera, tokens);

        (Grog3DSceneMeta meta, Grog3DPackedPoints structureBack, Grog3DPackedPoints geometryBack, Tensor tokensBack, Tensor cameraBack) = store.LoadScene(key);
        using (tokensBack)
        using (cameraBack)
        {
            Assert.Equal(new Grog3DSceneMeta(cube, 2, 123), meta);
            Assert.Equal(structure.Features, structureBack.Features);
            Assert.Equal(structure.Lengths, structureBack.Lengths);
            Assert.Equal(geometry.Features, geometryBack.Features);
            Assert.Equal(geometry.Lengths, geometryBack.Lengths);
            Assert.Equal(tokens.Shape, tokensBack.Shape);
            Assert.True(tokens.AsReadOnlySpan<float>().SequenceEqual(tokensBack.AsReadOnlySpan<float>()));
            Assert.Equal(3f, cameraBack.AsReadOnlySpan<float>()[7]);
        }

        Assert.Throws<HartsyInferenceException>(() => store.LoadScene(Key("another scene")));
    }

    [Fact]
    public void TheGeometryLatent_AndTheStructureCells_ComeBack()
    {
        Grog3DStageStore store = new(_folder);
        Grog3DStageKey key = Key("geometry");
        int[] coords = [0, 1, 2, 3, 0, 4, 5, 6];
        Tensor feats = new(new TensorShape(2, 3), DType.F32);
        new float[] { 1, 2, 3, 4, 5, 6 }.CopyTo(feats.AsSpan<float>());
        SparseTensor latent = new(feats, coords, 32);

        store.SaveGeometry(key, latent);
        store.SaveStructure(key, [9f, 8f], [0, 1, 1, 1]);

        SparseTensor back = store.LoadGeometry(key);
        Assert.Equal(coords, back.Coords);
        Assert.Equal(32, back.Resolution);
        Assert.Equal(new float[] { 1, 2, 3, 4, 5, 6 }, back.Feats.AsReadOnlySpan<float>().ToArray());
        Assert.Equal(new[] { 0, 1, 1, 1 }, store.LoadCells(key));
        back.Feats.Dispose();
        feats.Dispose();
    }

    [Fact]
    public void TheKeys_DependOnPhotosSeedStepsAndWeights_AndChainDownTheStages()
    {
        Grog3DModelFiles files = Files();
        Grog3DOptions options = new() { Seed = 1, StructureSteps = 2, GeometrySteps = 2 };

        Grog3DRunKey Make(Grog3DPhoto photo, Grog3DOptions o, Grog3DModelFiles f) => Grog3DRunKey.Create([photo], f, o, o.StructureSampler(), o.GeometrySampler());

        Grog3DRunKey baseKey = Make(Photo(7), options, files);
        Assert.Equal(baseKey.Geometry.Digest, Make(Photo(7), options, files).Geometry.Digest);

        Grog3DRunKey seed = Make(Photo(7), new Grog3DOptions { Seed = 2, StructureSteps = 2, GeometrySteps = 2 }, files);
        Assert.Equal(baseKey.Scene.Digest, seed.Scene.Digest);
        Assert.NotEqual(baseKey.Structure.Digest, seed.Structure.Digest);
        Assert.NotEqual(baseKey.Geometry.Digest, seed.Geometry.Digest);

        Grog3DRunKey geometrySteps = Make(Photo(7), new Grog3DOptions { Seed = 1, StructureSteps = 2, GeometrySteps = 3 }, files);
        Assert.Equal(baseKey.Structure.Digest, geometrySteps.Structure.Digest);
        Assert.NotEqual(baseKey.Geometry.Digest, geometrySteps.Geometry.Digest);

        Grog3DRunKey structureSteps = Make(Photo(7), new Grog3DOptions { Seed = 1, StructureSteps = 3, GeometrySteps = 2 }, files);
        Assert.Equal(baseKey.Scene.Digest, structureSteps.Scene.Digest);
        Assert.NotEqual(baseKey.Structure.Digest, structureSteps.Structure.Digest);

        Grog3DRunKey photos = Make(Photo(8), options, files);
        Assert.NotEqual(baseKey.Scene.Digest, photos.Scene.Digest);

        Grog3DRunKey weights = Make(Photo(7), options, Files(401));
        Assert.NotEqual(baseKey.Scene.Digest, weights.Scene.Digest);
    }

    [Fact]
    public void ResumingWithAnotherSeedOrOtherPhotos_IsRefused_BeforeAnyStageRuns()
    {
        Grog3DModelFiles files = Files();
        Grog3DStageStore store = new(_folder);
        Grog3DOptions made = new() { Seed = 1, StructureSteps = 2, GeometrySteps = 2, Store = store };
        Grog3DPhoto photo = Photo(7);
        Grog3DRunKey key = Grog3DRunKey.Create([photo], files, made, made.StructureSampler(), made.GeometrySampler());
        store.SaveStructure(key.Structure, [1f], [0, 1, 1, 1]);
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, files);

        HartsyInferenceException seed = Assert.Throws<HartsyInferenceException>(
            () => pipeline.Reconstruct([photo], new Grog3DOptions { Seed = 2, StructureSteps = 2, GeometrySteps = 2, Store = store }));
        Assert.Contains("another run", seed.Message);
        Assert.Contains("seed 1", seed.Message);
        Assert.Contains("seed 2", seed.Message);

        HartsyInferenceException otherPhotos = Assert.Throws<HartsyInferenceException>(
            () => pipeline.Reconstruct([Photo(9)], new Grog3DOptions { Seed = 1, StructureSteps = 2, GeometrySteps = 2, Store = store }));
        Assert.Contains("another run", otherPhotos.Message);

        HartsyInferenceException steps = Assert.Throws<HartsyInferenceException>(
            () => pipeline.Reconstruct([photo], new Grog3DOptions { Seed = 1, StructureSteps = 5, GeometrySteps = 2, Store = store }));
        Assert.Contains("another run", steps.Message);
    }

    [Fact]
    public void ALaterStageWithoutTheSceneMeta_IsRefused_BeforeAnyWeightIsRead()
    {
        Grog3DModelFiles files = Files();
        Grog3DStageStore store = new(_folder);
        Grog3DOptions options = new() { Seed = 1, StructureSteps = 2, GeometrySteps = 2, Store = store };
        Grog3DPhoto photo = Photo(7);
        Grog3DRunKey key = Grog3DRunKey.Create([photo], files, options, options.StructureSampler(), options.GeometrySampler());
        store.SaveGeometry(key.Geometry, new SparseTensor(new Tensor(new TensorShape(1, 2), DType.F32), [0, 0, 0, 0], 32));
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, files);

        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => pipeline.Reconstruct([photo], options));

        Assert.Contains("meta file", error.Message);
    }

    [Fact]
    public void WithoutPhotos_TheRunIsRefused_EvenWithAStore()
    {
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, Files());

        Assert.Throws<ArgumentException>(() => pipeline.Reconstruct([], new Grog3DOptions { Store = new Grog3DStageStore(_folder) }));
    }

    [Fact]
    public void ACancelledToken_StopsTheRunBeforeItsFirstStage()
    {
        using CpuBackend backend = new();
        Grog3DPipeline pipeline = new(backend, Files());
        using CancellationTokenSource source = new();
        source.Cancel();

        Assert.ThrowsAny<OperationCanceledException>(() => pipeline.Reconstruct([Photo(1)], new Grog3DOptions { StructureSteps = 1, GeometrySteps = 1 }, null, source.Token));
    }
}
