using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>A paged call with a length per sequence (docs/ATTENTION_CONTRACT.md §2): the sequences share one page buffer, and each reads
/// its rows through its own line of the page table. The host reference must give each sequence exactly the result of the contiguous call
/// over the rows its line names, and a table line too short for its sequence is malformed.</summary>
public sealed class AttentionPagedLengthsCallTests
{
    private const int Heads = 4, KvHeads = 2, HeadDim = 8, PageSize = 4, PoolPages = 8, Line = 3;

    private static Tensor Random(TensorShape shape, int seed)
    {
        Tensor tensor = new(shape, DType.F32);
        Random random = new(seed);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = random.NextSingle() * 2f - 1f;
        return tensor;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void EachSequenceAttendsTheRowsItsTableLineNames(bool causal)
    {
        int[][] lines = [[6, 1, 3], [0, 7, 7], [2, 5, 4]];
        int[] lengths = [10, 12, 1];
        using Tensor keys = Random(new TensorShape(1, KvHeads, PoolPages * PageSize, HeadDim), 1);
        using Tensor values = Random(keys.Shape, 2);
        using Tensor query = Random(new TensorShape(lines.Length, Heads, 1, HeadDim), 3);
        using Tensor table = new(new TensorShape(lines.Length, Line), DType.I32);
        for (int b = 0; b < lines.Length; b++) lines[b].CopyTo(table.AsSpan<int>().Slice(b * Line, Line));
        using Tensor output = new(new TensorShape(lines.Length, 1, Heads * HeadDim), DType.F32);
        using Tensor lse = new(new TensorShape(lines.Length, Heads, 1), DType.F32);
        AttentionCall paged = AttentionCall.FromPagedDecodeWithLengths(output, query, keys, values, new AttentionKvPages(table, PageSize, PoolPages - 1),
            lengths, causal, 0.4f, lse);
        using IBackend cpu = new CpuBackend();
        cpu.Attention(in paged);

        for (int b = 0; b < lines.Length; b++)
        {
            // The sequence's rows gathered by hand, then the contiguous call over them.
            using Tensor k = new(new TensorShape(1, KvHeads, lengths[b], HeadDim), DType.F32);
            using Tensor v = new(k.Shape, DType.F32);
            for (int r = 0; r < lengths[b]; r++)
            {
                int slot = lines[b][r / PageSize] * PageSize + r % PageSize;
                for (int h = 0; h < KvHeads; h++)
                {
                    keys.AsSpan<float>().Slice((h * PoolPages * PageSize + slot) * HeadDim, HeadDim).CopyTo(k.AsSpan<float>().Slice((h * lengths[b] + r) * HeadDim, HeadDim));
                    values.AsSpan<float>().Slice((h * PoolPages * PageSize + slot) * HeadDim, HeadDim).CopyTo(v.AsSpan<float>().Slice((h * lengths[b] + r) * HeadDim, HeadDim));
                }
            }
            using Tensor q = new(new TensorShape(1, Heads, 1, HeadDim), DType.F32);
            query.AsSpan<float>().Slice(b * Heads * HeadDim, Heads * HeadDim).CopyTo(q.AsSpan<float>());
            using Tensor expected = new(new TensorShape(1, 1, Heads * HeadDim), DType.F32);
            using Tensor expectedLse = new(new TensorShape(1, Heads, 1), DType.F32);
            AttentionHostReference.Run(AttentionCall.FromDecodeWithLengths(expected, q, k, v, [lengths[b]], causal, 0.4f, expectedLse));
            Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), output.AsReadOnlySpan<float>().Slice(b * Heads * HeadDim, Heads * HeadDim).ToArray());
            Assert.Equal(expectedLse.AsReadOnlySpan<float>().ToArray(), lse.AsReadOnlySpan<float>().Slice(b * Heads, Heads).ToArray());
        }
    }

    [Fact]
    public void ATableLineShorterThanItsSequenceIsMalformed()
    {
        using Tensor keys = Random(new TensorShape(1, KvHeads, PoolPages * PageSize, HeadDim), 1);
        using Tensor query = Random(new TensorShape(2, Heads, 1, HeadDim), 3);
        using Tensor table = new(new TensorShape(2, Line), DType.I32);
        using Tensor output = new(new TensorShape(2, 1, Heads * HeadDim), DType.F32);
        output.AsSpan<float>().Fill(-123f);
        // Three pages of four rows reach 12 keys; 13 need a fourth.
        AttentionCall call = AttentionCall.FromPagedDecodeWithLengths(output, query, keys, keys, new AttentionKvPages(table, PageSize, PoolPages - 1),
            [5, 13], true, 0.4f);
        using IBackend cpu = new CpuBackend();
        Assert.Throws<ArgumentException>(() => cpu.Attention(in call));
        Assert.All(output.AsReadOnlySpan<float>().ToArray(), value => Assert.Equal(-123f, value));
    }

    [Fact]
    public void APageTheReferenceReadsPastTheStatedHighestPageIsRefused()
    {
        using Tensor keys = Random(new TensorShape(1, KvHeads, PoolPages * PageSize, HeadDim), 1);
        using Tensor query = Random(new TensorShape(1, Heads, 1, HeadDim), 3);
        using Tensor table = new(new TensorShape(1, Line), DType.I32);
        ((ReadOnlySpan<int>)[0, 6, 2]).CopyTo(table.AsSpan<int>());
        using Tensor output = new(new TensorShape(1, 1, Heads * HeadDim), DType.F32);
        AttentionCall call = AttentionCall.FromPagedDecodeWithLengths(output, query, keys, keys, new AttentionKvPages(table, PageSize, 5), [8], true, 0.4f);
        Assert.Throws<ArgumentException>(() => AttentionHostReference.Run(in call));
    }
}
