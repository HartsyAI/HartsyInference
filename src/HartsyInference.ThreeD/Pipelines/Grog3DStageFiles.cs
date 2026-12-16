using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>What the later stages need to know about the scene besides the flows' inputs: the cube the meshes are normalised to, the photo count, the confident pixels, and the seed the stored
/// stages were sampled with.</summary>
internal readonly record struct Grog3DSceneMeta(PaddedCube Cube, int Views, int ConfidentPoints, long Seed);

/// <summary>The typed side of <see cref="Grog3DStageStore"/>: what each Grog3D stage writes to its file and reads back.</summary>
internal static class Grog3DStageFiles
{
    public static void SaveScene(this Grog3DStageStore store, Grog3DSceneMeta meta, Grog3DScenePoints points, float[] cameraTokens, Tensor tokens)
    {
        store.Save(Grog3DStageStore.Meta, new Dictionary<string, Array>
        {
            ["cube"] = new[] { meta.Cube.LoX, meta.Cube.LoY, meta.Cube.LoZ, meta.Cube.Side },
            ["info"] = new[] { meta.Views, meta.ConfidentPoints, (int)(meta.Seed & 0xFFFFFFFF), (int)(meta.Seed >> 32) },
        });
        store.Save(Grog3DStageStore.Scene, new Dictionary<string, Array>
        {
            ["structure.features"] = points.Structure.Features,
            ["structure.lengths"] = points.Structure.Lengths,
            ["geometry.features"] = points.Geometry.Features,
            ["geometry.lengths"] = points.Geometry.Lengths,
            ["camera"] = cameraTokens,
        });
        store.Save(Grog3DStageStore.Tokens, new Dictionary<string, Array>
        {
            ["shape"] = new[] { (int)tokens.Shape[0], (int)tokens.Shape[1], (int)tokens.Shape[2] },
            ["tokens"] = tokens.AsReadOnlySpan<float>().ToArray(),
        });
    }

    public static Grog3DSceneMeta LoadMeta(this Grog3DStageStore store)
    {
        Dictionary<string, Array> file = store.Load(Grog3DStageStore.Meta);
        float[] cube = Get<float>(file, "cube", 4);
        int[] info = Get<int>(file, "info", 4);
        return new Grog3DSceneMeta(new PaddedCube(cube[0], cube[1], cube[2], cube[3]), info[0], info[1], ((long)info[3] << 32) | (uint)info[2]);
    }

    public static (Grog3DSceneMeta Meta, Grog3DPackedPoints Structure, Grog3DPackedPoints Geometry, Tensor Tokens, Tensor Camera) LoadScene(this Grog3DStageStore store)
    {
        Grog3DSceneMeta meta = store.LoadMeta();
        Dictionary<string, Array> scene = store.Load(Grog3DStageStore.Scene);
        Dictionary<string, Array> tokenFile = store.Load(Grog3DStageStore.Tokens);
        int[] shape = Get<int>(tokenFile, "shape", 3);
        float[] values = Get<float>(tokenFile, "tokens", -1);
        if ((long)shape[0] * shape[1] * shape[2] != values.Length)
        {
            throw new HartsyInferenceException($"The stored DINOv3 tokens hold {values.Length} values for a [{shape[0]}, {shape[1]}, {shape[2]}] shape.");
        }

        Tensor tokens = new(new TensorShape(shape[0], shape[1], shape[2]), DType.F32);
        values.CopyTo(tokens.AsSpan<float>());
        Tensor camera = Grog3DPipeline.CameraTensor(Get<float>(scene, "camera", -1), meta.Views);
        return (meta,
            new Grog3DPackedPoints(Get<float>(scene, "structure.features", -1), Get<int>(scene, "structure.lengths", -1)),
            new Grog3DPackedPoints(Get<float>(scene, "geometry.features", -1), Get<int>(scene, "geometry.lengths", -1)),
            tokens, camera);
    }

    public static void SaveStructure(this Grog3DStageStore store, float[] latent, int[] cells) =>
        store.Save(Grog3DStageStore.Structure, new Dictionary<string, Array> { ["latent"] = latent, ["cells"] = cells });

    public static int[] LoadCells(this Grog3DStageStore store) => Get<int>(store.Load(Grog3DStageStore.Structure), "cells", -1);

    public static void SaveGeometry(this Grog3DStageStore store, SparseTensor latent) =>
        store.Save(Grog3DStageStore.Geometry, new Dictionary<string, Array>
        {
            ["coords"] = latent.Coords,
            ["info"] = new[] { latent.Channels, latent.Resolution },
            ["feats"] = latent.Feats.AsReadOnlySpan<float>().ToArray(),
        });

    public static SparseTensor LoadGeometry(this Grog3DStageStore store)
    {
        Dictionary<string, Array> file = store.Load(Grog3DStageStore.Geometry);
        int[] coords = Get<int>(file, "coords", -1), info = Get<int>(file, "info", 2);
        float[] feats = Get<float>(file, "feats", -1);
        int count = coords.Length / 4;
        if (coords.Length % 4 != 0 || (long)count * info[0] != feats.Length)
        {
            throw new HartsyInferenceException($"The stored shape latent holds {feats.Length} values for {count} cells of {info[0]} channels.");
        }

        Tensor values = new(new TensorShape(count, info[0]), DType.F32);
        feats.CopyTo(values.AsSpan<float>());
        return new SparseTensor(values, coords, info[1]);
    }

    private static T[] Get<T>(Dictionary<string, Array> file, string name, int length)
    {
        if (!file.TryGetValue(name, out Array? array) || array is not T[] typed)
        {
            throw new HartsyInferenceException($"The stage file has no {typeof(T).Name} array '{name}'.");
        }

        if (length >= 0 && typed.Length != length)
        {
            throw new HartsyInferenceException($"The stage file's '{name}' holds {typed.Length} values, not {length}.");
        }

        return typed;
    }
}
