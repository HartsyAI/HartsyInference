using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>Z-Image converter naming: the bf16 Ming-Image DiT ships <c>all_x_embedder.2-1.*</c> and <c>all_final_layer.2-1.*</c>,
/// which map to the canonical <c>x_embedder.*</c> / <c>final_layer.*</c>. Conflicting and mis-shaped layouts are refused by name.</summary>
public sealed class ZImageCheckpointConverterTests
{
    private const int Hidden = 3840;
    private const int PatchDim = 64;

    private static Tensor T(long rows, long cols) => new(new TensorShape(rows, cols), DType.F32);
    private static Tensor V(long n) => new(new TensorShape(n), DType.F32);

    private static Dictionary<string, Tensor> Embedders(string xPrefix, string finalPrefix, int patchDim = PatchDim)
    {
        return new Dictionary<string, Tensor>
        {
            [$"{xPrefix}weight"] = T(Hidden, patchDim),
            [$"{xPrefix}bias"] = V(Hidden),
            [$"{finalPrefix}adaLN_modulation.1.weight"] = T(Hidden, 256),
            [$"{finalPrefix}adaLN_modulation.1.bias"] = V(Hidden),
            [$"{finalPrefix}linear.weight"] = T(patchDim, Hidden),
            [$"{finalPrefix}linear.bias"] = V(patchDim),
            ["cap_embedder.1.weight"] = T(Hidden, 2560),
        };
    }

    [Fact]
    public void AliasLayout_IsAcceptedAndRenamedToCanonicalNames()
    {
        ZImageCheckpointConverter.ConvertedWeights result = ZImageCheckpointConverter.Convert(Embedders("all_x_embedder.2-1.", "all_final_layer.2-1."));

        Assert.True(result.Transformer.ContainsKey("x_embedder.weight"));
        Assert.True(result.Transformer.ContainsKey("x_embedder.bias"));
        Assert.True(result.Transformer.ContainsKey("final_layer.linear.weight"));
        Assert.True(result.Transformer.ContainsKey("final_layer.adaLN_modulation.1.weight"));
        Assert.DoesNotContain(result.Transformer.Keys, k => k.StartsWith("all_", StringComparison.Ordinal));
    }

    [Fact]
    public void AliasLayout_UnderWrapperPrefix_IsAccepted()
    {
        Dictionary<string, Tensor> wrapped = [];
        foreach (KeyValuePair<string, Tensor> kv in Embedders("all_x_embedder.2-1.", "all_final_layer.2-1."))
            wrapped["model.diffusion_model." + kv.Key] = kv.Value;

        ZImageCheckpointConverter.ConvertedWeights result = ZImageCheckpointConverter.Convert(wrapped);

        Assert.True(result.Transformer.ContainsKey("x_embedder.weight"));
        Assert.True(result.Transformer.ContainsKey("final_layer.linear.weight"));
    }

    [Fact]
    public void CanonicalLayout_IsUnchanged()
    {
        ZImageCheckpointConverter.ConvertedWeights result = ZImageCheckpointConverter.Convert(Embedders("x_embedder.", "final_layer."));

        Assert.True(result.Transformer.ContainsKey("x_embedder.weight"));
        Assert.True(result.Transformer.ContainsKey("final_layer.linear.weight"));
    }

    [Fact]
    public void ConflictingEmbedderNames_AreRefusedByName()
    {
        Dictionary<string, Tensor> both = Embedders("all_x_embedder.2-1.", "final_layer.");
        both["x_embedder.weight"] = T(Hidden, PatchDim);

        ArgumentException error = Assert.Throws<ArgumentException>(() => ZImageCheckpointConverter.Convert(both));

        Assert.Contains("x_embedder", error.Message);
        Assert.Contains("all_x_embedder.2-1.weight", error.Message);
    }

    [Fact]
    public void ConflictingFinalLayerNames_AreRefusedByName()
    {
        Dictionary<string, Tensor> both = Embedders("x_embedder.", "all_final_layer.2-1.");
        both["final_layer.linear.weight"] = T(PatchDim, Hidden);

        ArgumentException error = Assert.Throws<ArgumentException>(() => ZImageCheckpointConverter.Convert(both));

        Assert.Contains("final_layer", error.Message);
    }

    [Fact]
    public void AliasLayout_WithMismatchedPatchWidth_IsRefusedByName()
    {
        // x_embedder maps a 32-wide patch to the hidden size, but the final layer still emits 64: the pair cannot be one DiT.
        Dictionary<string, Tensor> mismatched = Embedders("all_x_embedder.2-1.", "all_final_layer.2-1.", patchDim: 32);
        mismatched["all_final_layer.2-1.linear.weight"] = T(PatchDim, Hidden);

        ArgumentException error = Assert.Throws<ArgumentException>(() => ZImageCheckpointConverter.Convert(mismatched));

        Assert.Contains("final_layer.linear.weight", error.Message);
    }

    [Fact]
    public void AliasLayout_WithWrongEmbedderRank_IsRefusedByName()
    {
        Dictionary<string, Tensor> bad = Embedders("all_x_embedder.2-1.", "all_final_layer.2-1.");
        bad["all_x_embedder.2-1.weight"] = V(Hidden * PatchDim);

        ArgumentException error = Assert.Throws<ArgumentException>(() => ZImageCheckpointConverter.Convert(bad));

        Assert.Contains("x_embedder.weight", error.Message);
    }

    /// <summary>A Zeta-Chroma-shaped header: a 3072-wide <c>x_embedder</c>, a <c>dec_net.*</c> pixel head, and optionally a leftover
    /// <c>final_layer.linear</c> whose input width is not the 3072 hidden size. Z-Image's embedder checks would refuse that last one.</summary>
    private static Dictionary<string, Tensor> ZetaShaped(bool withDecNet, bool withLeftoverFinalLayer)
    {
        const int zetaHidden = 3072, zetaPatch = 768;
        Dictionary<string, Tensor> w = new()
        {
            ["x_embedder.weight"] = T(zetaHidden, zetaPatch),
            ["x_embedder.bias"] = V(zetaHidden),
            ["cap_embedder.1.weight"] = T(zetaHidden, 2560),
        };
        if (withDecNet)
            w["dec_net.0.weight"] = T(zetaPatch, zetaHidden);
        if (withLeftoverFinalLayer)
        {
            w["final_layer.linear.weight"] = T(zetaPatch, 2048);
            w["final_layer.linear.bias"] = V(zetaPatch);
        }
        return w;
    }

    [Fact]
    public void ZetaShapedHeader_ConvertsThroughTheZImageConverter_WithoutTheZImageEmbedderChecks()
    {
        ZImageCheckpointConverter.ConvertedWeights result = ZImageCheckpointConverter.Convert(ZetaShaped(withDecNet: true, withLeftoverFinalLayer: true));

        Assert.Equal(3072, result.Transformer["x_embedder.weight"].Shape[0]);
        Assert.True(result.Transformer.ContainsKey("dec_net.0.weight"));
    }

    [Fact]
    public void ZetaShapedHeader_ConvertsThroughTheZetaConverter()
    {
        ZImageCheckpointConverter.ConvertedWeights result = ZetaChromaCheckpointConverter.Convert(ZetaShaped(withDecNet: true, withLeftoverFinalLayer: true));

        Assert.Equal(3072, result.Transformer["x_embedder.weight"].Shape[0]);
        Assert.True(ZetaChromaCheckpointConverter.IsZetaChroma(result.Transformer));
    }

    [Fact]
    public void SameShapesWithoutDecNet_AreStillRefusedByName()
    {
        // The Z-Image checks stay in force for a checkpoint that is not Zeta-Chroma: the same leftover head is refused here.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            ZImageCheckpointConverter.Convert(ZetaShaped(withDecNet: false, withLeftoverFinalLayer: true)));

        Assert.Contains("final_layer.linear.weight", error.Message);
    }

    /// <summary>Runs only when HARTSY_MING_IMAGE_DIT names an existing file; otherwise reported as skipped, never passed.</summary>
    [MingImageRealHeaderFact("HARTSY_MING_IMAGE_DIT")]
    public void RealMingInt8Header_EmbedderAndFinalLayer_ConvertWithPlainNames()
    {
        string path = Environment.GetEnvironmentVariable("HARTSY_MING_IMAGE_DIT")!;
        using SafeTensorsLoader loader = new();
        loader.Load(path);

        // The whole DiT is 6 GB; the converter test needs only the non-quantised embedder, final-layer and caption tensors,
        // which are BF16 and carry no weight_scale companion. Layer names are checked against the header alone.
        int maxLayer = loader.Descriptors.Keys
            .Where(k => k.StartsWith("layers.", StringComparison.Ordinal))
            .Select(k => int.Parse(k.AsSpan(7, k.IndexOf('.', 7) - 7)))
            .Max();
        Assert.Equal(29, maxLayer);

        Dictionary<string, Tensor> subset = [];
        foreach (string key in loader.Descriptors.Keys)
        {
            bool embedderOrHead = key.StartsWith("x_embedder.", StringComparison.Ordinal)
                || key.StartsWith("final_layer.", StringComparison.Ordinal)
                || key.StartsWith("cap_embedder.", StringComparison.Ordinal)
                || key.StartsWith("t_embedder.", StringComparison.Ordinal);
            if (embedderOrHead)
                subset[key] = loader.GetTensor(key);
        }

        ZImageCheckpointConverter.ConvertedWeights result = ZImageCheckpointConverter.Convert(subset);

        Tensor xEmbedder = result.Transformer["x_embedder.weight"];
        Tensor finalLinear = result.Transformer["final_layer.linear.weight"];
        Assert.Equal(Hidden, xEmbedder.Shape[0]);
        Assert.Equal(PatchDim, xEmbedder.Shape[1]);
        Assert.Equal(PatchDim, finalLinear.Shape[0]);
        Assert.Equal(Hidden, finalLinear.Shape[1]);
    }
}

/// <summary>A fact that is reported as skipped (never passed) when the named environment variable is unset or not an existing file.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
internal sealed class MingImageRealHeaderFactAttribute : FactAttribute
{
    public MingImageRealHeaderFactAttribute(string environmentVariable)
    {
        string? path = Environment.GetEnvironmentVariable(environmentVariable);
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            Skip = $"SKIPPED: {environmentVariable} is unset or not an existing file; real-header check did not run.";
    }
}
