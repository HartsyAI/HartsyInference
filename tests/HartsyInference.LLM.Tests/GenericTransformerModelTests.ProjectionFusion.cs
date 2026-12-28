using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests;

public sealed unsafe partial class GenericTransformerModelTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SeparateCpuProjectionsRefusePackedExecutionBeforeOpeningCheckpoint(bool partial)
    {
        ArgumentException error = Assert.Throws<ArgumentException>(() => GgufLanguageModel.LoadCore(
            "unused.gguf", lowVramQuant: false, dequantizeToF32: partial,
            keepQuantized: partial ? new HashSet<DType> { DType.Q4_K } : null,
            trackCpuExpertStacks: false, skipProjectionFusion: true));
        Assert.Equal("skipProjectionFusion", error.ParamName);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SeparateCpuProjectionsPreservePrefillAndDecodeLogits(bool fusedSource)
    {
        _rng = 0x3f325ec1u;
        TransformerConfig config = Cfg() with { AttentionBias = !fusedSource };
        Dictionary<string, Tensor> weights = Weights(config);
        using GenericTransformer normal = new(config);
        using GenericTransformer separate = new(config, skipProjectionFusion: true);
        HashSet<Tensor> owned = new(weights.Values, ReferenceEqualityComparer.Instance);
        try
        {
            if (fusedSource)
            {
                for (int layer = 0; layer < config.NumLayers; layer++)
                {
                    string prefix = $"model.layers.{layer}.self_attn.";
                    Tensor fused = ProjectionOps.ConcatRows(weights[prefix + "q_proj.weight"],
                        weights[prefix + "k_proj.weight"], weights[prefix + "v_proj.weight"]);
                    owned.Add(fused);
                    weights[prefix + "qkv_proj.weight"] = fused;
                    foreach (string projection in new[] { "q", "k", "v" })
                    {
                        weights.Remove(prefix + projection + "_proj.weight");
                        weights.Remove(prefix + projection + "_proj.bias");
                    }
                }
            }
            normal.LoadWeights(weights, "model");
            separate.LoadWeights(weights, "model");
            // Only the original tensors remain. This also excludes a partial QK copy or a
            // duplicated bias and checks that fused source weights are still the ones used.
            Assert.True(new HashSet<Tensor>(weights.Values, ReferenceEqualityComparer.Instance)
                .SetEquals(separate.EnumerateWeights(includeRedundantSplits: false)));
            long Bytes(GenericTransformer model) => model.EnumerateWeights().Sum(t => t.DType.ComputeByteCount(t.ElementCount));
            long qkv = fusedSource ? 0 : (config.QDim + 2 * config.KvDim) * (config.HiddenSize + 1);
            long gateUp = 2 * config.IntermediateSize * config.HiddenSize;
            Assert.Equal(config.NumLayers * (qkv + gateUp) * sizeof(float), Bytes(normal) - Bytes(separate));

            using CpuBackend backend = new();
            using FixedKvCache first = new(config.NumLayers, 1, config.NumKvHeads, config.HeadDim, 16);
            using FixedKvCache second = new(config.NumLayers, 1, config.NumKvHeads, config.HeadDim, 16);
            int[][] steps = [[3, 7, 11, 2], [8], [16]];
            foreach (int[] ids in steps)
            {
                using Tensor expected = normal.Forward(backend, ids, first.CurrentLength, first);
                using Tensor actual = separate.Forward(backend, ids, second.CurrentLength, second);
                using Tensor fusedScores = normal.ProjectLogits(backend, expected, ids.Length);
                using Tensor scores = separate.ProjectLogits(backend, actual, ids.Length);
                Assert.Equal(DType.F32, scores.DType);
                float[] reference = fusedScores.AsReadOnlySpan<float>().ToArray();
                Assert.Contains(reference, x => MathF.Abs(x) > 1e-3f);
                Assert.True(fusedScores.AsReadOnlySpan<int>().SequenceEqual(scores.AsReadOnlySpan<int>()),
                    $"F32 logits changed at length {first.CurrentLength}.");
            }
        }
        finally
        {
            owned.UnionWith(normal.EnumerateWeights());
            owned.UnionWith(separate.EnumerateWeights());
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }

    [Fact]
    public void SkippingProjectionFusionAlsoDisablesThePartialQkCopy()
    {
        using IDisposable knobs = KnobProfile.Create("partial-qk").With(EngineKnobs.QkFusion, true).Push();
        _rng = 0x82cb9937u;
        TransformerConfig config = Cfg() with { NumLayers = 1 };
        Dictionary<string, Tensor> weights = Weights(config);
        using GenericTransformer normal = new(config);
        using GenericTransformer separate = new(config, skipProjectionFusion: true);
        HashSet<Tensor> owned = new(weights.Values, ReferenceEqualityComparer.Instance);
        try
        {
            // Loader-only mixed dtype fixture to exercise the secondary QK branch.
            const string value = "model.layers.0.self_attn.v_proj.weight";
            weights[value] = weights[value].CastTo(DType.F16);
            owned.Add(weights[value]);
            normal.LoadWeights(weights, "model");
            separate.LoadWeights(weights, "model");
            long qk = config.QDim + config.KvDim;
            Assert.Contains(normal.EnumerateWeights(), t => t.Shape.Rank == 2 && t.Shape[0] == qk);
            Assert.Contains(normal.EnumerateWeights(), t => t.Shape.Rank == 1 && t.Shape[0] == qk);
            Assert.True(new HashSet<Tensor>(weights.Values, ReferenceEqualityComparer.Instance).SetEquals(separate.EnumerateWeights()));
        }
        finally
        {
            owned.UnionWith(normal.EnumerateWeights());
            owned.UnionWith(separate.EnumerateWeights());
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }
}
