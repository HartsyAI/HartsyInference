using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.LLM.Tests;

public sealed class MuseGlimmerPackedCpuTests
{
    [Fact]
    public void PackedProjectionCoversThePrefillTailAndAppliesBias()
    {
        const int width = 512, heads = 3, headWidth = 12, outputs = heads * headWidth, rows = 11;
        using CpuBackend cpu = new();
        using Tensor packed = PackWeights(outputs, width);
        using Tensor wide = GgufDequantizer.Dequantize(packed, DType.F32);
        using Tensor inputs = new(new TensorShape(1, rows, width), DType.F32);
        using Tensor bias = new(new TensorShape(outputs), DType.F32);
        using Tensor actual = new(new TensorShape(1, rows, heads, headWidth), DType.F32);
        using Tensor expected = new(actual.Shape, DType.F32);
        Span<float> x = inputs.AsSpan<float>();
        for (int i = 0; i < x.Length; i++) x[i] = MathF.Sin(i * 0.23f) * 0.5f;
        Span<float> b = bias.AsSpan<float>();
        for (int i = 0; i < b.Length; i++) b[i] = i * 0.03125f;

        ProjectionOps.Project(cpu, actual, inputs, packed, bias, lowVram: true);
        cpu.Linear(expected, inputs, wide, bias);
        Assert.True(actual.AsSpan<float>().ToArray().Zip(expected.AsSpan<float>().ToArray(),
            (a, e) => MathF.Abs(a - e)).Max() < 0.04f);
        using Tensor shortOutput = new(new TensorShape(1, rows - 1, outputs), DType.F32);
        Assert.Throws<ArgumentException>(() => cpu.Linear(shortOutput, inputs, packed, bias));
    }

    [Fact]
    public void PackedEmbeddingGathersAndNormalizesOnlyRequestedRows()
    {
        const int hidden = 256, vocab = 17;
        TransformerConfig config = new()
        {
            HiddenSize = hidden, IntermediateSize = hidden, NumLayers = 0, NumHeads = 2,
            NumKvHeads = 1, HeadDim = 128, VocabSize = vocab, TieWordEmbeddings = true,
            EmbeddingScale = 1.5f, EmbeddingRmsNorm = true,
        };
        using Tensor table = PackWeights(vocab, hidden);
        using Tensor finalNorm = new(new TensorShape(hidden), DType.F32);
        using GenericTransformer packed = new(config);
        using GenericTransformer wide = new(config);
        Dictionary<string, Tensor> weights = new()
        {
            ["model.embed_tokens.weight"] = table,
            ["model.norm.weight"] = finalNorm,
        };
        packed.LoadWeightsCore(weights, "model", null, null, keepPackedEmbedding: true);
        using Tensor widenedTable = GgufDequantizer.Dequantize(table, DType.F32);
        weights["model.embed_tokens.weight"] = widenedTable;
        wide.LoadWeights(weights, "model");
        using Tensor actual = new(new TensorShape(1, 4, hidden), DType.F32);
        using Tensor expected = new(actual.Shape, DType.F32);

        int[] ids = [vocab - 1, 0, 2, vocab - 1];
        packed.EmbedLookup(actual, ids);
        wide.EmbedLookup(expected, ids);
        Assert.Same(table, packed.EmbeddingTable);
        Assert.True(actual.AsSpan<float>().SequenceEqual(expected.AsSpan<float>()));
    }

    private static unsafe Tensor PackWeights(int outputs, int width)
    {
        TensorShape shape = new(outputs, width);
        using Tensor source = new(shape, DType.F32);
        Span<float> values = source.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = 0.2f * MathF.Sin(i * 0.317f) + 0.13f * MathF.Cos(i * 0.113f);
        Tensor packed = new(shape, DType.Q4_K);
        GgufCodecRegistry.Get(packed.DType).QuantizeFromF32((float*)source.DataPointer, (byte*)packed.DataPointer, source.ElementCount);
        return packed;
    }
}
