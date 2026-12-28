using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The lifetime probe counts each disposal, including duplicate releases of tied weights.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class LlamaStyleEncoderOwnershipTests
{
    private static readonly LlamaStyleEncoderConfig Config = new()
    {
        NumLayers = 1, HiddenSize = 4, VocabSize = 8, IntermediateSize = 4,
        NumQueryHeads = 1, NumKvHeads = 1, HeadDim = 4, HasFfnSandwichNorms = true,
    };

    private static Dictionary<string, Tensor> Weights(Tensor embedding, Tensor norm, Tensor projection) => new()
    {
        ["embed_tokens.weight"] = embedding,
        ["norm.weight"] = norm,
        ["layers.0.input_layernorm.weight"] = norm,
        ["layers.0.post_attention_layernorm.weight"] = norm,
        ["layers.0.pre_feedforward_layernorm.weight"] = norm,
        ["layers.0.post_feedforward_layernorm.weight"] = norm,
        ["layers.0.self_attn.q_norm.weight"] = norm,
        ["layers.0.self_attn.k_norm.weight"] = norm,
        ["layers.0.self_attn.q_proj.weight"] = projection,
        ["layers.0.self_attn.k_proj.weight"] = projection,
        ["layers.0.self_attn.v_proj.weight"] = projection,
        ["layers.0.self_attn.o_proj.weight"] = projection,
        ["layers.0.mlp.gate_proj.weight"] = projection,
        ["layers.0.mlp.up_proj.weight"] = projection,
        ["layers.0.mlp.down_proj.weight"] = projection,
    };

    [Fact]
    public void ReplacementReleasesWidenedTableAndTiedNormButBorrowsF32AndProjections()
    {
        using Tensor embedding = new(new TensorShape(8, 4), DType.BF16);
        using Tensor norm = new(new TensorShape(4), DType.F16);
        using Tensor projection = new(new TensorShape(4, 4), DType.F16);
        using Tensor replacement = new(embedding.Shape, DType.F32);
        using Tensor scale = new(norm.Shape, DType.F32);
        using TensorFaultProbe probe = new();
        using LlamaStyleEncoder encoder = new(Config);
        encoder.LoadWeights(Weights(embedding, norm, projection));
        Tensor[] first = encoder.EnumerateWeights().ToArray();
        Assert.Equal(DType.F32, first[0].DType);
        Assert.Equal(DType.F32, first[1].DType);
        Assert.Equal(7, first.Count(t => ReferenceEquals(t, first[1])));
        Assert.Empty(probe.Leaks(first[0], first[1]));

        encoder.LoadWeights(Weights(replacement, scale, projection));
        Assert.Empty(probe.Leaks());
        Assert.Same(replacement, encoder.EnumerateWeights().First());
        Assert.Contains(scale, encoder.EnumerateWeights());
        encoder.Dispose();
        Assert.Empty(encoder.EnumerateWeights());
        Assert.Throws<ObjectDisposedException>(() => encoder.LoadWeights(Weights(embedding, norm, projection)));
        Assert.Empty(probe.Leaks());
        foreach (Tensor source in new[] { embedding, norm, projection, replacement, scale })
            Assert.False(source.AsSpan<byte>().IsEmpty);
    }

    [Fact]
    public void GemmaAddsOneOnceWithoutMutatingSharedBorrowedScales()
    {
        using Tensor table = new(new TensorShape(8, 4), DType.F32);
        using Tensor storage = new(new TensorShape(4), DType.F32);
        storage.AsSpan<float>().Fill(2f);
        using Tensor view = storage.Reshape(storage.Shape);
        using Tensor projection = new(new TensorShape(4, 4), DType.F32);
        using TensorFaultProbe probe = new();
        using LlamaStyleEncoder encoder = new(Config with { RmsNormScalePlusOne = true });
        for (int i = 0; i < 2; i++)
        {
            encoder.LoadWeights(Weights(table, view, projection));
            Tensor folded = encoder.EnumerateWeights().ElementAt(1);
            Assert.NotSame(view, folded);
            Assert.Equal(3f, folded.AsSpan<float>()[0]);
            Assert.Empty(probe.Leaks(folded));
        }
        encoder.Dispose();
        Assert.Empty(probe.Leaks());
        Assert.Equal(2f, view.AsSpan<float>()[0]);
    }

    [Fact]
    public void FailedNormAllocationReleasesTheWidenedEmbeddingImmediately()
    {
        using Tensor embedding = new(new TensorShape(8, 4), DType.BF16);
        using Tensor norm = new(new TensorShape(4), DType.F16);
        using Tensor projection = new(new TensorShape(4, 4), DType.F16);
        using TensorFaultProbe probe = new()
        {
            FailWhen = (creating, tensor) => !creating && tensor.DType == DType.F32 && tensor.Shape.Rank == 1,
        };
        using LlamaStyleEncoder encoder = new(Config);
        Assert.Throws<InjectedTensorFault>(() => encoder.LoadWeights(Weights(embedding, norm, projection)));
        Assert.Empty(encoder.EnumerateWeights());
        Assert.Contains(probe.Created, entry => entry.Tensor.Shape.Rank == 2);
        Assert.Empty(probe.Leaks());
        Assert.False(embedding.AsSpan<byte>().IsEmpty);
        Assert.False(norm.AsSpan<byte>().IsEmpty);
    }

    [Fact]
    public void LateFailureReleasesCastsAndUnpackedWeightsBeforeRetry()
    {
        using Tensor embedding = new(new TensorShape(8, 4), DType.BF16);
        using Tensor norm = new(new TensorShape(4), DType.F16);
        using Tensor projection = new(new TensorShape(4, 4), DType.F16);
        // A Comfy NVFP4 projection with one block scale per 16 columns.
        using Tensor packed = new(new TensorShape(128, 32), DType.U8);
        using Tensor blocks = new(new TensorShape(128, 4), DType.F8E4M3);
        using Tensor scalar = new(new TensorShape(1), DType.F32);
        scalar.AsSpan<float>()[0] = 1f;
        Dictionary<string, Tensor> weights = Weights(embedding, norm, projection);
        weights["layers.0.self_attn.q_proj.weight"] = packed;
        weights["layers.0.self_attn.q_proj.weight_scale"] = blocks;
        weights["layers.0.self_attn.q_proj.weight_scale_2"] = scalar;
        weights.Remove("layers.0.mlp.down_proj.weight");

        using TensorFaultProbe probe = new();
        using LlamaStyleEncoder encoder = new(Config);
        Assert.Throws<KeyNotFoundException>(() => encoder.LoadWeights(weights));
        Assert.Empty(encoder.EnumerateWeights());
        Assert.Contains(probe.Created, record => record.Tensor.DType == DType.F16);
        Assert.Empty(probe.Leaks());

        weights["layers.0.mlp.down_proj.weight"] = projection;
        encoder.LoadWeights(weights);
        Assert.Contains(encoder.EnumerateWeights(), t => t.DType == DType.F16 && !ReferenceEquals(projection, t));
        encoder.Dispose();
        Assert.Empty(probe.Leaks());
        Assert.False(packed.AsSpan<byte>().IsEmpty);
        Assert.False(blocks.AsSpan<byte>().IsEmpty);
        Assert.Equal(1f, scalar.AsSpan<float>()[0]);
    }
}
