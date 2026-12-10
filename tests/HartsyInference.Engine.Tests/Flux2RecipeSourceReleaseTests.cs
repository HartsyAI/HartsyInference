using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The FLUX.2 recipe closes its checkpoint's mapping after the load only when no loaded weight still reads from it.</summary>
/// <remarks>The cast weights come from <see cref="Flux2Recipe.NarrowOnLoad"/>, as <c>Construct</c> builds them.</remarks>
public sealed class Flux2RecipeSourceReleaseTests : IDisposable
{
    private static readonly float[] First = [1f, 2f, 3f, 4f, 5f, 6f];
    private static readonly float[] Second = [-1.5f, 0.25f, 8f, -3f];
    private static readonly byte[] Fp8Bytes = [0x38, 0x40, 0x44, 0x48];
    private static readonly ResolvedModelVariant Klein = Variant(Flux2Variants.Klein4B);
    private static readonly ResolvedModelVariant Ovb = Variant(Flux2Variants.OpenVisionBanana4B);
    private readonly string _dir = Directory.CreateTempSubdirectory("flux2-source-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void ABf16KleinIsNarrowedIntoCopiesAndItsMappingClosed()
    {
        using CheckpointSource source = CheckpointSource.Open(Write("klein", DType.BF16, DType.BF16));
        AssertReleased(source, Narrow(Klein, source));
    }

    [Fact]
    public void AnOvbF32CheckpointIsNarrowedToF16AndItsMappingClosed()
    {
        using CheckpointSource source = CheckpointSource.Open(Write("ovb", DType.F32, DType.F32));
        Dictionary<string, Tensor> cast = Narrow(Ovb, source);
        Assert.All(cast.Values, weight => Assert.Equal(DType.F16, weight.DType));
        AssertReleased(source, cast);
    }

    [Fact]
    public void EveryShardOfAShardedCheckpointIsClosed()
    {
        string first = Write("shard-1", DType.BF16, DType.BF16, "a.");
        string second = Write("shard-2", DType.BF16, DType.BF16, "b.");
        using CheckpointSource source = CheckpointSource.OpenShards([first, second]);
        Assert.Equal(4, source.Weights.Count);
        AssertReleased(source, Narrow(Klein, source));
    }

    [Fact]
    public void AKleinF32TensorIsKeptAsReadAndHoldsTheMappingOpen()
    {
        CheckpointSource source = CheckpointSource.Open(Write("klein-f32", DType.BF16, DType.F32));
        AssertKept(source, Narrow(Klein, source), "second");
    }

    [Fact]
    public void AnFp8TensorPassesThroughAndHoldsTheMappingOpen()
    {
        CheckpointSource source = CheckpointSource.Open(WriteWithFp8());
        Dictionary<string, Tensor> cast = Narrow(Klein, source);
        Assert.Same(source.Weights["fp8"], cast["fp8"]);
        AssertKept(source, cast, "fp8");
    }

    [Fact]
    public void AViewIntoTheMappingCountsAsBorrowedEvenWhenItIsANewObject()
    {
        CheckpointSource source = CheckpointSource.Open(Write("view", DType.BF16, DType.F16));
        Dictionary<string, Tensor> cast = Narrow(Klein, source);
        // The only borrowed weight is a new object over the mapping, as a NarrowOnLoad that returned a view would give.
        cast["second"] = source.Weights["second"].Reshape(new TensorShape(2, 2));
        AssertKept(source, cast, "second");
    }

    /// <summary>A split of a quantized fused weight is a fresh copy of the rows whose scales are still views of the source's: with every other
    /// weight narrowed, those scales are all that reads the file.</summary>
    [Fact]
    public void ASplitQuantizedWeightHoldsTheMappingOpenForItsScales()
    {
        CheckpointSource source = CheckpointSource.Open(Write("split-quant", DType.BF16, DType.F32));
        Tensor scales = source.Weights["second"].SliceRows(0, 2);
        using Tensor split = new(new TensorShape(2, 3), DType.I8)
        {
            QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = scales },
        };
        using Tensor narrowed = Flux2Recipe.NarrowOnLoad(Klein, source.Weights["first"]);
        using CompositeDisposable prepared = new();

        IDisposable owner = Flux2Recipe.ReleaseUnborrowedSource(source, [narrowed, split], prepared);

        Assert.NotSame(prepared, owner);
        Assert.False(MappedTensorReads.IsMappingClosed(scales));
        Assert.Equal(Second[..2], scales.AsReadOnlySpan<float>().ToArray());
        owner.Dispose();
    }

    [Fact]
    public void ACastDictionaryClearedBeforeTheCheckIsRefused()
    {
        using CheckpointSource source = CheckpointSource.Open(Write("cleared", DType.BF16, DType.BF16));
        Dictionary<string, Tensor> cast = Narrow(Klein, source);
        Dictionary<string, Tensor> cleared = [];
        using CompositeDisposable prepared = new();

        Assert.Throws<InvalidOperationException>(() => Flux2Recipe.ReleaseUnborrowedSource(source, cleared.Values, prepared));
        Assert.All(source.Weights.Values, weight => Assert.False(MappedTensorReads.IsMappingClosed(weight)));
        DisposeCopies(source, cast);
    }

    private static void AssertReleased(CheckpointSource source, Dictionary<string, Tensor> cast)
    {
        using CompositeDisposable prepared = new();

        IDisposable owner = Flux2Recipe.ReleaseUnborrowedSource(source, cast.Values, prepared);

        Assert.Same(prepared, owner);
        Assert.All(source.Weights.Values, weight => Assert.True(MappedTensorReads.IsMappingClosed(weight)));
        foreach ((string name, Tensor copy) in cast)
        {
            Assert.Equal(name.EndsWith("first", StringComparison.Ordinal) ? First : Second, Floats(copy));
            copy.Dispose();
        }
    }

    private static void AssertKept(CheckpointSource source, Dictionary<string, Tensor> cast, string borrowed)
    {
        byte[] expected = cast[borrowed].AsReadOnlySpan<byte>().ToArray();
        using CompositeDisposable prepared = new();

        IDisposable owner = Flux2Recipe.ReleaseUnborrowedSource(source, cast.Values, prepared);

        Assert.NotSame(prepared, owner);
        // A closed mapping here would leave the borrowed weight reading freed pages.
        Assert.False(MappedTensorReads.IsMappingClosed(cast[borrowed]));
        Assert.Equal(expected, cast[borrowed].AsReadOnlySpan<byte>().ToArray());
        owner.Dispose();
        Assert.True(MappedTensorReads.IsMappingClosed(cast[borrowed]));
        DisposeCopies(source, cast);
    }

    /// <summary>The cast dictionary <c>Construct</c> builds: every weight through <see cref="Flux2Recipe.NarrowOnLoad"/>.</summary>
    private static Dictionary<string, Tensor> Narrow(ResolvedModelVariant variant, CheckpointSource source) =>
        source.Weights.ToDictionary(kvp => kvp.Key, kvp => Flux2Recipe.NarrowOnLoad(variant, kvp.Value));

    private static void DisposeCopies(CheckpointSource source, Dictionary<string, Tensor> cast)
    {
        foreach ((string name, Tensor tensor) in cast)
        {
            if (!ReferenceEquals(tensor, source.Weights[name]))
                tensor.Dispose();
        }
    }

    /// <summary>A checkpoint with a six-value "first" and a four-value "second" weight, stored in the given dtypes.</summary>
    private string Write(string file, DType firstDtype, DType secondDtype, string prefix = "")
    {
        string path = Path.Combine(_dir, file + ".safetensors");
        using Tensor first = Stored(First, firstDtype);
        using Tensor second = Stored(Second, secondDtype);
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { [prefix + "first"] = first, [prefix + "second"] = second });
        return path;
    }

    /// <summary>A BF16 "first" weight beside a raw E4M3 "fp8" weight with no scale companion, as an FP8 build stores it.</summary>
    private string WriteWithFp8()
    {
        string path = Path.Combine(_dir, "fp8.safetensors");
        using Tensor first = Stored(First, DType.BF16);
        using Tensor fp8 = new(new TensorShape(Fp8Bytes.Length), DType.F8E4M3);
        Fp8Bytes.CopyTo(fp8.AsSpan<byte>());
        SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { ["first"] = first, ["fp8"] = fp8 });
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

    private static ResolvedModelVariant Variant(ModelVariant variant) =>
        new("flux2", variant, ModelVariantSource.CallerHint, "test");
}
