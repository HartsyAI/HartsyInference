using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>What a run's meta file holds: the cube the lattices cover, the number of views and the confident points.</summary>
internal readonly record struct Grog3DSceneMeta(PaddedCube Cube, int Views, int ConfidentPoints);

/// <summary>The stages of a Grog3D run as the arrays of <see cref="Grog3DStageStore"/> files.</summary>
internal static class Grog3DStageFiles
{
    /// <summary>Writes the meta, scene and token files of a scene.</summary>
    public static void SaveScene(this Grog3DStageStore store, Grog3DStageKey key, Grog3DSceneMeta meta, Grog3DScenePoints points, float[] cameraTokens, Tensor tokens)
    {
        store.Save(Grog3DStageStore.Meta, new Dictionary<string, Array>
        {
            ["cube"] = new[] { meta.Cube.LoX, meta.Cube.LoY, meta.Cube.LoZ, meta.Cube.Side },
            ["info"] = new[] { meta.Views, meta.ConfidentPoints },
        }, key);
        store.Save(Grog3DStageStore.Scene, new Dictionary<string, Array>
        {
            ["structure.features"] = points.Structure.Features,
            ["structure.lengths"] = points.Structure.Lengths,
            ["geometry.features"] = points.Geometry.Features,
            ["geometry.lengths"] = points.Geometry.Lengths,
            ["camera"] = cameraTokens,
        }, key);
        store.Save(Grog3DStageStore.Tokens, new Dictionary<string, Array>
        {
            ["shape"] = new[] { (int)tokens.Shape[0], (int)tokens.Shape[1], (int)tokens.Shape[2] },
            ["tokens"] = tokens.AsReadOnlySpan<float>().ToArray(),
        }, key);
    }

    /// <summary>Reads the meta file.</summary>
    public static Grog3DSceneMeta LoadMeta(this Grog3DStageStore store, Grog3DStageKey key)
    {
        Dictionary<string, Array> file = store.Load(Grog3DStageStore.Meta, key);
        float[] cube = Get<float>(file, "cube", 4);
        int[] info = Get<int>(file, "info", 2);
        return new Grog3DSceneMeta(new PaddedCube(cube[0], cube[1], cube[2], cube[3]), info[0], info[1]);
    }

    /// <summary>Reads the scene: its meta, both packed lattices, and the token tensors (the caller owns them).</summary>
    public static (Grog3DSceneMeta Meta, Grog3DPackedPoints Structure, Grog3DPackedPoints Geometry, Tensor Tokens, Tensor Camera) LoadScene(this Grog3DStageStore store, Grog3DStageKey key)
    {
        Grog3DSceneMeta meta = store.LoadMeta(key);
        Dictionary<string, Array> scene = store.Load(Grog3DStageStore.Scene, key);
        Dictionary<string, Array> tokenFile = store.Load(Grog3DStageStore.Tokens, key);
        int[] shape = Get<int>(tokenFile, "shape", 3);
        float[] values = Get<float>(tokenFile, "tokens", -1);
        if ((long)shape[0] * shape[1] * shape[2] != values.Length)
        {
            throw new HartsyInferenceException($"The stored DINOv3 tokens hold {values.Length} values for a [{shape[0]}, {shape[1]}, {shape[2]}] shape.");
        }

        Grog3DPackedPoints structure = new(Get<float>(scene, "structure.features", -1), Get<int>(scene, "structure.lengths", -1));
        Grog3DPackedPoints geometry = new(Get<float>(scene, "geometry.features", -1), Get<int>(scene, "geometry.lengths", -1));
        Tensor tokens = new(new TensorShape(shape[0], shape[1], shape[2]), DType.F32);
        try
        {
            values.CopyTo(tokens.AsSpan<float>());
            return (meta, structure, geometry, tokens, Grog3DPipeline.CameraTensor(Get<float>(scene, "camera", -1), meta.Views));
        }
        catch
        {
            tokens.Dispose();
            throw;
        }
    }

    /// <summary>Writes the sampled structure latent and its occupied cells.</summary>
    public static void SaveStructure(this Grog3DStageStore store, Grog3DStageKey key, float[] latent, int[] cells) =>
        store.Save(Grog3DStageStore.Structure, new Dictionary<string, Array> { ["latent"] = latent, ["cells"] = cells }, key);

    /// <summary>The occupied cells (<c>[N, 4]</c> batch, x, y, z) of the stored structure.</summary>
    public static int[] LoadCells(this Grog3DStageStore store, Grog3DStageKey key) => Get<int>(store.Load(Grog3DStageStore.Structure, key), "cells", -1);

    /// <summary>Writes the sampled shape latent.</summary>
    public static void SaveGeometry(this Grog3DStageStore store, Grog3DStageKey key, SparseTensor latent) =>
        store.Save(Grog3DStageStore.Geometry, new Dictionary<string, Array>
        {
            ["coords"] = latent.Coords,
            ["info"] = new[] { latent.Channels, latent.Resolution },
            ["feats"] = latent.Feats.AsReadOnlySpan<float>().ToArray(),
        }, key);

    /// <summary>The stored shape latent; the caller owns its features.</summary>
    public static SparseTensor LoadGeometry(this Grog3DStageStore store, Grog3DStageKey key)
    {
        Dictionary<string, Array> file = store.Load(Grog3DStageStore.Geometry, key);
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
