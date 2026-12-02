using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The FLUX.2 recipe closes its checkpoint's mapping after the load only when no loaded weight still reads from it.</summary>
public sealed class Flux2RecipeSourceReleaseTests : IDisposable
{
    private static readonly float[] Narrowed = [1f, 2f, 3f, 4f, 5f, 6f];
    private static readonly float[] Kept = [-1.5f, 0.25f, 8f, -3f];
    private readonly string _dir = Directory.CreateTempSubdirectory("flux2-source-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void WhenEveryWeightIsANarrowedCopyTheMappingIsClosedAndTheCopiesStillRead()
    {
        using CheckpointSource source = CheckpointSource.Open(Write(DType.BF16, DType.BF16));
        Dictionary<string, Tensor> cast = source.Weights.ToDictionary(kvp => kvp.Key, kvp => kvp.Value.CastTo(DType.F16));
        using CompositeDisposable prepared = new();

        IDisposable owner = Flux2Recipe.ReleaseUnborrowedSource(source, cast, prepared);

        Assert.Same(prepared, owner);
        Assert.All(source.Weights.Values, weight => Assert.True(MappedTensorReads.IsMappingClosed(weight)));
        Assert.Equal(Narrowed, Floats(cast["narrowed"]));
        Assert.Equal(Kept, Floats(cast["kept"]));
        foreach (Tensor copy in cast.Values) copy.Dispose();
    }

    [Fact]
    public void ABorrowedWeightKeepsTheMappingOpenUntilTheOwnerIsDisposed()
    {
        // Mirrors NarrowOnLoad: a BF16 weight is narrowed into a copy, an F16 one passes through as the file's own view.
        CheckpointSource source = CheckpointSource.Open(Write(DType.BF16, DType.F16));
        Dictionary<string, Tensor> cast = new()
        {
            ["narrowed"] = source.Weights["narrowed"].CastTo(DType.F16),
            ["kept"] = source.Weights["kept"],
        };
        using CompositeDisposable prepared = new();

        IDisposable owner = Flux2Recipe.ReleaseUnborrowedSource(source, cast, prepared);

        Assert.NotSame(prepared, owner);
        // A closed mapping here would leave the borrowed weight reading freed pages.
        Assert.False(MappedTensorReads.IsMappingClosed(cast["kept"]));
        Assert.Equal(Kept, Floats(cast["kept"]));
        owner.Dispose();
        Assert.True(MappedTensorReads.IsMappingClosed(cast["kept"]));
        cast["narrowed"].Dispose();
    }

    /// <summary>A checkpoint with a six-value weight "narrowed" and a four-value weight "kept", stored in the given dtypes.</summary>
    private string Write(DType narrowedDtype, DType keptDtype)
    {
        string path = Path.Combine(_dir, $"{narrowedDtype}-{keptDtype}.safetensors");
        using Tensor narrowed = Stored(Narrowed, narrowedDtype);
        using Tensor kept = Stored(Kept, keptDtype);
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["narrowed"] = narrowed, ["kept"] = kept });
        return path;
    }

    private static Tensor Stored(float[] values, DType dtype)
    {
        using Tensor f32 = new(new TensorShape(values.Length), DType.F32);
        values.AsSpan().CopyTo(f32.AsSpan<float>());
        return f32.CastTo(dtype);
    }

    private static float[] Floats(Tensor tensor)
    {
        using Tensor f32 = tensor.CastTo(DType.F32);
        return f32.AsSpan<float>().ToArray();
    }
}
