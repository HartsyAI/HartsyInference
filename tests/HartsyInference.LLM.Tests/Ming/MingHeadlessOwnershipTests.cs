using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Ming;

// NativeBuffer.LiveBytes covers the entire process.
[CollectionDefinition(nameof(MingHeadlessOwnershipTests), DisableParallelization = true)]
public sealed class MingHeadlessCounters;

[Collection(nameof(MingHeadlessOwnershipTests))]
public sealed class MingHeadlessOwnershipTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void HeadlessCastsAndFusionsReleaseOnFailureAndDisposeWhileInputsStayBorrowed(bool includeEmbedding)
    {
        const string prefix = "connector.model";
        const string lastWeight = prefix + ".layers.1.mlp.down_proj.weight";
        const string bias = prefix + ".layers.0.self_attn.q_proj.bias";
        const string projection = prefix + ".layers.0.self_attn.o_proj.weight";
        TransformerConfig config = MingTestData.TinyConnector() with { Bidirectional = !includeEmbedding };
        Dictionary<string, Tensor> inputs = MingTestData.Load("connector.safetensors");
        try
        {
            using Tensor norm = inputs[prefix + ".norm.weight"].CastTo(DType.BF16);
            using Tensor qBias = inputs[bias].CastTo(DType.F16);
            using Tensor view = inputs[projection].SliceRows(0, config.HiddenSize);
            using Tensor embedding = new(new TensorShape(config.VocabSize, config.HiddenSize), DType.BF16);
            embedding.AsSpan<ushort>().Fill(0x3f80);
            Dictionary<string, Tensor> mixed = new(inputs)
            {
                [prefix + ".norm.weight"] = norm, [bias] = qBias, [projection] = view,
            };
            if (includeEmbedding) mixed[prefix + ".embed_tokens.weight"] = embedding;

            GC.Collect();
            GC.WaitForPendingFinalizers();
            long before = NativeBuffer.LiveBytes;
            mixed.Remove(lastWeight);
            KeyNotFoundException failure = Assert.Throws<KeyNotFoundException>(() =>
                GenericTransformer.LoadOwnedHeadless(config, mixed, prefix, includeEmbedding));
            Assert.Contains(lastWeight, failure.Message);
            Assert.Equal(before, NativeBuffer.LiveBytes);

            mixed[lastWeight] = inputs[lastWeight];
            using (GenericTransformer model = GenericTransformer.LoadOwnedHeadless(config, mixed, prefix, includeEmbedding))
            {
                if (includeEmbedding)
                {
                    Tensor table = Assert.IsType<Tensor>(model.EmbeddingTable);
                    Assert.Equal(DType.F32, table.DType);
                    Assert.Equal(1f, table.AsReadOnlySpan<float>()[0]);
                }
                else
                {
                    Assert.Null(model.EmbeddingTable);
                }
                Tensor[] placed = model.EnumerateWeights().ToArray();
                Assert.Contains(view, placed);
                Tensor[] copies = placed.Except(mixed.Values).ToArray();
                Assert.Contains(copies, static t => t.Shape.Rank == 2 && t.Shape[0] == 64 && t.Shape[1] == 32);
                Assert.Contains(copies, static t => t.Shape.Rank == 2 && t.Shape[0] == 128 && t.Shape[1] == 32);
                Assert.True(NativeBuffer.LiveBytes > before);
            }
            Assert.Equal(before, NativeBuffer.LiveBytes);
            Assert.Equal(inputs[projection].AsReadOnlySpan<float>()[0], view.AsReadOnlySpan<float>()[0]);
            Assert.Equal((ushort)0x3f80, embedding.AsReadOnlySpan<ushort>()[0]);
            Assert.False(norm.AsReadOnlySpan<ushort>().IsEmpty);
            Assert.False(qBias.AsReadOnlySpan<Half>().IsEmpty);
        }
        finally
        {
            foreach (Tensor tensor in inputs.Values) tensor.Dispose();
        }
    }
}
