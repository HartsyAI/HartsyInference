using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The umT5 batch encode on a tiny random encoder (no pretrained weights): the padded-keeping path returns every row the encoder produced,
/// and against the zeroing path it differs only on the padded rows, where the zeroing path writes zeros. It also refuses a token set whose length is
/// not the batch's.</summary>
[Trait("Category", "SyntheticSmoke")]
[Collection(GlobalKnobStore.Name)]
public sealed class UmT5KeepPaddingTests
{
    private const int DModel = 16, Heads = 2, DKv = 8, DFf = 32, Layers = 1, Vocab = 20, Buckets = 32, Length = 4;

    // Token 0 is the padding id. The second context has two real tokens and two pad positions.
    private static readonly int[] Full = [5, 6, 7, 1];
    private static readonly int[] Padded = [4, 1, 0, 0];

    [Fact]
    public void KeepingPaddingDiffersFromZeroingOnlyOnThePaddedRows()
    {
        Dictionary<string, Tensor> weights = TinyWeights(seed: 61);
        try
        {
            using T5TextEncoder encoder = Encoder(weights);
            using CpuBackend backend = new();

            Tensor[] kept = VideoRecipeUtils.EncodeUmT5PromptBatchKeepingPadding(backend, encoder, DModel, Length, Full, Padded);
            Tensor[] zeroed = VideoRecipeUtils.EncodeUmT5PromptBatch(backend, encoder, DModel, Length, zeroPaddedRows: true, [Full, Padded]);
            try
            {
                for (int context = 0; context < 2; context++)
                {
                    float[] keptRows = kept[context].AsReadOnlySpan<float>().ToArray();
                    float[] zeroedRows = zeroed[context].AsReadOnlySpan<float>().ToArray();
                    Assert.Equal(Length * DModel, keptRows.Length);
                    for (int row = 0; row < Length; row++)
                    {
                        bool isPad = context == 1 && row >= 2;
                        for (int c = 0; c < DModel; c++)
                        {
                            int at = row * DModel + c;
                            if (isPad)
                            {
                                Assert.NotEqual(0f, keptRows[at]);
                                Assert.Equal(0f, zeroedRows[at]);
                            }
                            else
                            {
                                Assert.Equal(zeroedRows[at], keptRows[at]);
                            }
                        }
                    }
                }
                Assert.All(kept.SelectMany(t => t.AsReadOnlySpan<float>().ToArray()), v => Assert.True(float.IsFinite(v)));
            }
            finally
            {
                foreach (Tensor t in kept.Concat(zeroed))
                    t.Dispose();
            }
        }
        finally
        {
            LongCatTestData.DisposeAll(weights);
        }
    }

    [Fact]
    public void ATokenSetOfTheWrongLengthIsRefused()
    {
        Dictionary<string, Tensor> weights = TinyWeights(seed: 62);
        try
        {
            using T5TextEncoder encoder = Encoder(weights);
            using CpuBackend backend = new();
            int[] tooShort = [4, 1];

            ArgumentException error = Assert.Throws<ArgumentException>(() =>
                VideoRecipeUtils.EncodeUmT5PromptBatchKeepingPadding(backend, encoder, DModel, Length, Full, tooShort));
            Assert.Equal("tokenSets", error.ParamName);
        }
        finally
        {
            LongCatTestData.DisposeAll(weights);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OnlyMissingPositionBiasBuffersAreChargedAndTheEncoderReleasesThem(bool perLayer)
    {
        Dictionary<string, Tensor> weights = TinyWeights(seed: 63);
        try
        {
            using CpuBackend backend = new();
            using T5TextEncoder encoder = Encoder(TwoBlocks(weights), layers: 2, perLayer: perLayer);
            using TensorFaultProbe probe = new();
            int buffers = perLayer ? 2 : 1;
            const long one = Heads * Length * Length * sizeof(float);
            Assert.Equal(buffers * one, encoder.MissingPositionBiasBytes(Length));
            Assert.Empty(probe.Created);

            encoder.EncodeAtLayer(backend, [Full], layerCount: 1, applyFinalNorm: false).Dispose();
            Assert.Equal(perLayer ? one : 0, encoder.MissingPositionBiasBytes(Length));
            encoder.Encode(backend, [Full, Padded]).Dispose();
            Assert.Equal(0, encoder.MissingPositionBiasBytes(Length));
            TensorFaultProbe.Record[] cached = [.. probe.Created.Where(r => r.Disposals == 0
                && r.Tensor.Shape.Equals(new TensorShape(1, Heads, Length, Length)))];
            Assert.Equal(buffers, cached.Length);

            const int shorter = Length - 1;
            Assert.Equal((long)buffers * Heads * shorter * shorter * sizeof(float), encoder.MissingPositionBiasBytes(shorter));
            encoder.Encode(backend, [Full[..shorter]]).Dispose();
            Assert.All(cached, r => Assert.Equal(1, r.Disposals));
            Assert.Equal(0, encoder.MissingPositionBiasBytes(shorter));
            Assert.Equal(buffers * one, encoder.MissingPositionBiasBytes(Length));
            TensorFaultProbe.Record[] replaced = [.. probe.Created.Where(r => r.Disposals == 0
                && r.Tensor.Shape.Equals(new TensorShape(1, Heads, shorter, shorter)))];
            Assert.Equal(buffers, replaced.Length);

            encoder.Dispose();
            encoder.Dispose();
            Assert.All(replaced, r => Assert.Equal(1, r.Disposals));
            Assert.Throws<ObjectDisposedException>(() => encoder.MissingPositionBiasBytes(Length));
            Assert.All(weights.Values, t => Assert.True(float.IsFinite(t.AsReadOnlySpan<float>()[0])));
        }
        finally
        {
            LongCatTestData.DisposeAll(weights);
        }
    }

    [Theory]
    [InlineData(false, false, true)]
    [InlineData(true, true, false)]
    public void EveryFailedEncodeAllocationReleasesItsIntermediates(bool gated, bool perLayer, bool masked)
    {
        Dictionary<string, Tensor> weights = TinyWeights(seed: 71);
        try
        {
            using CpuBackend backend = new();
            Dictionary<string, Tensor> checkpoint = TwoBlocks(weights, gated);
            int[][]? masks = masked ? [[1, 1, 1, 1]] : null;
            int events;
            float[] expected;
            using (TensorFaultProbe baseline = new())
            {
                using T5TextEncoder encoder = Encoder(checkpoint, layers: 2, perLayer: perLayer, gated: gated);
                using Tensor output = encoder.Encode(backend, [Full], masks);
                events = baseline.Events;
                encoder.Dispose();
                Assert.Empty(baseline.Leaks(output));
                expected = output.AsReadOnlySpan<float>().ToArray();
            }
            Assert.True(events > 0);
            for (int at = 1; at <= events; at++)
            {
                using TensorFaultProbe probe = new() { FailAtEvent = at };
                using T5TextEncoder encoder = Encoder(checkpoint, layers: 2, perLayer: perLayer, gated: gated);
                Assert.Throws<InjectedTensorFault>(() => encoder.Encode(backend, [Full], masks));
                if (at == events)
                {
                    // The final normalization failed after populating all biases. Retry on that same cache.
                    Assert.Equal(0, encoder.MissingPositionBiasBytes(Length));
                    using Tensor retry = encoder.Encode(backend, [Full], masks);
                    Assert.Equal(expected, retry.AsReadOnlySpan<float>().ToArray());
                }
                encoder.Dispose();
                Assert.Empty(probe.Leaks());
            }
            Assert.All(weights.Values, t => Assert.True(float.IsFinite(t.AsReadOnlySpan<float>()[0])));
        }
        finally
        {
            LongCatTestData.DisposeAll(weights);
        }
    }

    [Fact]
    public void ReturnedHiddenStateSurvivesEncoderDisposalAndMatchesTheNormalizedOutput()
    {
        Dictionary<string, Tensor> weights = TinyWeights(seed: 72);
        try
        {
            using CpuBackend backend = new();
            using T5TextEncoder encoder = Encoder(weights);
            using TensorFaultProbe probe = new();
            using Tensor hidden = encoder.EncodeAtLayer(backend, [Full, Padded], layerCount: 1, applyFinalNorm: false);
            using Tensor normalized = encoder.Encode(backend, [Full, Padded]);
            encoder.Dispose();
            Assert.Empty(probe.Leaks(hidden, normalized));
            using Tensor expected = new(hidden.Shape, DType.F32);
            backend.RmsNorm(expected, hidden, weights["encoder.final_layer_norm.weight"], 1e-6f);
            Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), normalized.AsReadOnlySpan<float>().ToArray());
        }
        finally
        {
            LongCatTestData.DisposeAll(weights);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DisposingAnEncoderReleasesOnlyItsCastsEvenWhenLoadingFails(bool missingFinalNorm)
    {
        Dictionary<string, Tensor> weights = TinyWeights(seed: 97);
        try
        {
            foreach (string name in weights.Keys.ToArray())
            {
                Tensor original = weights[name];
                weights[name] = original.CastTo(DType.F16);
                original.Dispose();
            }
            Dictionary<string, Tensor> input = new(weights);
            if (missingFinalNorm) input.Remove("encoder.final_layer_norm.weight");
            using TensorFaultProbe probe = new();
            using T5TextEncoder encoder = new(new T5TextEncoderConfig
            {
                DModel = DModel, DFf = DFf, DKv = DKv, NumHeads = Heads, NumLayers = Layers, VocabSize = Vocab,
                RelativeAttentionNumBuckets = Buckets,
            });
            if (missingFinalNorm) Assert.Throws<KeyNotFoundException>(() => encoder.LoadWeights(input));
            else encoder.LoadWeights(input);
            Assert.Equal(missingFinalNorm ? 4 : 5, probe.Created.Count);
            TensorFaultProbe.Record[] first = [.. probe.Created];
            encoder.LoadWeights(weights);
            Assert.All(first, r => Assert.Equal(1, r.Disposals));
            encoder.Dispose();
            encoder.Dispose();
            Assert.All(probe.Created, r => Assert.Equal(1, r.Disposals));
            Assert.All(weights.Values, weight => Assert.False(weight.AsReadOnlySpan<Half>().IsEmpty));
        }
        finally
        {
            LongCatTestData.DisposeAll(weights);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FailedPromptReleasesTheTextWeightsAndPreservesTheFirstError(bool failPreload)
    {
        Dictionary<string, Tensor> weights = TinyWeights(seed: 67);
        try
        {
            using T5TextEncoder encoder = Encoder(weights);
            using ResidencyRecorder recorder = ResidencyRecorder.Create();
            InvalidOperationException original = new("Injected prompt failure");
            List<string> attempts = [];
            recorder.OnCall = call =>
            {
                attempts.Add(call.Kind);
                if (!failPreload) return;
                if (call.Kind == "preload") throw original;
                if (call.Kind == "free") throw new InvalidOperationException("Secondary release failure");
            };
            // If preload succeeds, fail at the first allocation inside Encode.
            using TensorFaultProbe probe = new() { FailAtEvent = 1, MakeFault = _ => original };
            Assert.Same(original, Assert.Throws<InvalidOperationException>(() =>
                VideoRecipeUtils.EncodeUmT5PromptBatch(recorder.Backend, encoder, DModel, Length, zeroPaddedRows: true,
                    [Full, Padded], preload: true)));
            Assert.Equal(new[] { "preload", "free" }, attempts);
            if (!failPreload)
            {
                Assert.NotNull(probe.FaultSite);
                Assert.NotEmpty(recorder.Calls[0].Tensors);
                Assert.Equal(recorder.Calls[0].Tensors, recorder.Calls[1].Tensors);
                Assert.Empty(recorder.Held);
            }
        }
        finally
        {
            LongCatTestData.DisposeAll(weights);
        }
    }

    [Fact]
    public void FailedTextWeightReleaseDisposesEveryUnreturnedPromptSlice()
    {
        Dictionary<string, Tensor> weights = TinyWeights(seed: 68);
        try
        {
            using T5TextEncoder encoder = Encoder(weights);
            using ResidencyRecorder recorder = ResidencyRecorder.Create();
            InvalidOperationException failure = new("Injected release failure");
            recorder.OnCall = call =>
            {
                if (call.Kind == "free") throw failure;
            };
            using TensorFaultProbe probe = new();
            Assert.Same(failure, Assert.Throws<InvalidOperationException>(() =>
                VideoRecipeUtils.EncodeUmT5PromptBatch(recorder.Backend, encoder, DModel, Length, zeroPaddedRows: true,
                    [Full, Padded], preload: true)));
            TensorFaultProbe.Record[] slices = [.. probe.Created.Where(r => r.Tensor.Shape.Equals(new TensorShape(1, Length, DModel)))];
            Assert.Equal(2, slices.Length);
            Assert.All(slices, slice => Assert.Equal(1, slice.Disposals));
        }
        finally
        {
            LongCatTestData.DisposeAll(weights);
        }
    }

    private static T5TextEncoder Encoder(Dictionary<string, Tensor> weights, int layers = Layers, bool perLayer = false, bool gated = true)
    {
        T5TextEncoder encoder = new(new T5TextEncoderConfig
        {
            DModel = DModel, DFf = DFf, DKv = DKv, NumHeads = Heads, NumLayers = layers, VocabSize = Vocab,
            RelativeAttentionNumBuckets = Buckets, UsePerLayerPositionBias = perLayer,
            GatedFeedForward = gated, UseReluActivation = !gated,
        });
        encoder.LoadWeights(weights);
        return encoder;
    }

    private static Dictionary<string, Tensor> TwoBlocks(Dictionary<string, Tensor> weights, bool gated = true)
    {
        // Aliased checkpoint tables still produce two independent cached biases on umT5.
        Dictionary<string, Tensor> checkpoint = new(weights);
        foreach ((string key, Tensor value) in weights)
        {
            if (!key.StartsWith("encoder.block.0.", StringComparison.Ordinal)) continue;
            string name = gated ? key : key.Replace(".wi_0.", ".wi.", StringComparison.Ordinal);
            checkpoint[name] = value;
            checkpoint[name.Replace("block.0.", "block.1.", StringComparison.Ordinal)] = value;
        }
        return checkpoint;
    }

    /// <summary>The tensors the encoder reads for a one-layer gated umT5-shaped model (shared embedding table, one block, final norm).</summary>
    private static Dictionary<string, Tensor> TinyWeights(int seed)
    {
        Tensor R(int r, int c, int s) => LongCatTestData.Random(new TensorShape([r, c]), seed + s, 0.2f);
        Tensor V(int n, int s) => LongCatTestData.Random(new TensorShape([n]), seed + s, 0.2f);
        return new Dictionary<string, Tensor>
        {
            ["shared.weight"] = R(Vocab, DModel, 1),
            ["encoder.final_layer_norm.weight"] = V(DModel, 2),
            ["encoder.block.0.layer.0.layer_norm.weight"] = V(DModel, 3),
            ["encoder.block.0.layer.0.SelfAttention.q.weight"] = R(Heads * DKv, DModel, 4),
            ["encoder.block.0.layer.0.SelfAttention.k.weight"] = R(Heads * DKv, DModel, 5),
            ["encoder.block.0.layer.0.SelfAttention.v.weight"] = R(Heads * DKv, DModel, 6),
            ["encoder.block.0.layer.0.SelfAttention.o.weight"] = R(DModel, Heads * DKv, 7),
            ["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] = R(Buckets, Heads, 8),
            ["encoder.block.0.layer.1.layer_norm.weight"] = V(DModel, 9),
            ["encoder.block.0.layer.1.DenseReluDense.wi_0.weight"] = R(DFf, DModel, 10),
            ["encoder.block.0.layer.1.DenseReluDense.wi_1.weight"] = R(DFf, DModel, 11),
            ["encoder.block.0.layer.1.DenseReluDense.wo.weight"] = R(DModel, DFf, 12),
        };
    }
}
