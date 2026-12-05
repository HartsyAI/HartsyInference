using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes.Video;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>The MovieRoll refusals: quantized checkpoints and LoRA requests have no path and are refused, and the shared device fit keeps the LongCat
/// message. The DiT's own device fit is <see cref="MovieRollDitFitTests"/>.</summary>
[Trait("Category", "Integration")]
public sealed class MovieRollWeightsRefusalTests
{
    private const long Gb = 1024L * 1024 * 1024;

    [Fact]
    public void LongCatMessage_IsUnchangedThroughTheSharedFit()
    {
        string? refusal = VideoWeightFit.Decide("Vulkan", 12 * Gb, 20 * Gb, "LongCat", " (its INT8 weights widen to F32 on this backend)");
        Assert.StartsWith("LongCat cannot run on Vulkan: this backend has no weight streaming", refusal);
        Assert.Contains("(its INT8 weights widen to F32 on this backend)", refusal);
    }

    [Fact]
    public void QuantizedDtypes_AreRefused_AndFloatDtypesAreNot()
    {
        Assert.NotNull(MovieRollRecipe.QuantRefusal([DType.F32, DType.I8]));
        Assert.Null(MovieRollRecipe.QuantRefusal([DType.F32, DType.BF16, DType.F16]));
    }

    [Fact]
    public void LoraAdapters_AreRefused_AndNoAdaptersAreNot()
    {
        Assert.NotNull(MovieRollRecipe.LoraRefusal(hasAdapters: true));
        Assert.Null(MovieRollRecipe.LoraRefusal(hasAdapters: false));
    }
}
