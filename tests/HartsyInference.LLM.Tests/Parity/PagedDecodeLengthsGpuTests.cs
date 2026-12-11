using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>CUDA row <c>flash.decode.lengths.paged</c>: sequences sharing one page buffer, each read through its own line of the page
/// table, against the host reference for the same call. The tolerance is the contiguous lengths row's, fixed before the kernel ran:
/// 2e-5 on the output and 2e-5 relative to the larger of 1 and the value on the LSE. Pages no line names, and the rows of a named page
/// past a sequence's length, hold NaN, so a read of any of them shows.</summary>
[Trait("Category", "GpuIntegration")]
[Collection("AttentionSemantics")]
public sealed class PagedDecodeLengthsGpuTests
{
    public static TheoryData<int, int, int, int, int, int> Shapes => new()
    {
        // sequences, heads, kv heads, head dim, page size, pages per line
        { 3, 8, 2, 64, 4, 5 },
        { 5, 16, 2, 256, 4, 9 },       // the Qwen4 attention layer: 16 query heads over 2, head dim 256, groups of 4
        { 2, 4, 4, 128, 16, 4 },
        { 64, 16, 2, 256, 4, 33 },     // a prefill pass's rows, each its own selection
    };

    [CudaTheory]
    [MemberData(nameof(Shapes))]
    public void TheCudaKernelMatchesTheHostReference(int sequences, int heads, int kvHeads, int dim, int pageSize, int line)
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        if (!backend.DecodeLengthsServedForTest(dim, heads / kvHeads, DType.F32)) return;
        int pool = 2 * sequences * line + 8;
        Random random = new(11);
        using Tensor keys = Filled(new TensorShape(1, kvHeads, pool * pageSize, dim), random);
        using Tensor values = Filled(keys.Shape, random);
        using Tensor query = Filled(new TensorShape(sequences, heads, 1, dim), random);
        using Tensor table = new(new TensorShape(sequences, line), DType.I32);
        int[] lengths = new int[sequences];
        bool[] read = new bool[pool * pageSize];
        Span<int> entries = table.AsSpan<int>();
        for (int b = 0; b < sequences; b++)
        {
            lengths[b] = b % 3 == 2 ? random.Next(1, pageSize + 1) : random.Next(line * pageSize - pageSize + 1, line * pageSize + 1);
            for (int p = 0; p < line; p++)
            {
                entries[b * line + p] = random.Next(pool);
                for (int r = 0; r < pageSize; r++)
                    if (p * pageSize + r < lengths[b]) read[entries[b * line + p] * pageSize + r] = true;
            }
        }
        // Rows no sequence reads are NaN.
        for (int h = 0; h < kvHeads; h++)
            for (int slot = 0; slot < read.Length; slot++)
                if (!read[slot])
                {
                    keys.AsSpan<float>().Slice((h * read.Length + slot) * dim, dim).Fill(float.NaN);
                    values.AsSpan<float>().Slice((h * read.Length + slot) * dim, dim).Fill(float.NaN);
                }
        using Tensor output = new(new TensorShape(sequences, 1, heads * dim), DType.F32);
        using Tensor lse = new(new TensorShape(sequences, heads, 1), DType.F32);
        using Tensor expected = new(output.Shape, DType.F32);
        using Tensor expectedLse = new(lse.Shape, DType.F32);
        AttentionKvPages pages = new(table, pageSize, pool - 1);
        float scale = 1f / MathF.Sqrt(dim);
        AttentionCall call = AttentionCall.FromPagedDecodeWithLengths(output, query, keys, values, pages, lengths, causal: true, scale, lse);
        AttentionHostReference.Run(call with { Output = call.Output with { Storage = expected }, Lse = expectedLse });

        using AttentionEvidenceSession evidence = AttentionEvidence.Begin(64);
        backend.Attention(in call);
        backend.Sync();
        Assert.Equal("flash.decode.lengths.paged",
            Assert.Single(evidence.Snapshot(), e => e.Kind == AttentionEvidenceKind.Execution).Implementation);
        ReadOnlySpan<float> want = expected.AsReadOnlySpan<float>(), got = output.AsReadOnlySpan<float>();
        for (int i = 0; i < want.Length; i++) Assert.True(Math.Abs(want[i] - got[i]) <= 2e-5f, $"output {i}: {got[i]}, expected {want[i]}");
        ReadOnlySpan<float> wantLse = expectedLse.AsReadOnlySpan<float>(), gotLse = lse.AsReadOnlySpan<float>();
        for (int i = 0; i < wantLse.Length; i++)
            Assert.True(Math.Abs(wantLse[i] - gotLse[i]) <= 2e-5f * Math.Max(1f, Math.Abs(wantLse[i])), $"LSE {i}: {gotLse[i]}, expected {wantLse[i]}");
    }

    /// <summary>The contiguous lengths row keeps its calls: a paged call never reaches it, and its own call is still its.</summary>
    [CudaFact]
    public void TheContiguousRowKeepsItsCallsAndThePagedRowTakesOnlyPagedOnes()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Random random = new(3);
        using Tensor keys = Filled(new TensorShape(1, 2, 64, 64), random);
        using Tensor query = Filled(new TensorShape(1, 8, 1, 64), random);
        using Tensor output = new(new TensorShape(1, 1, 8 * 64), DType.F32);
        using Tensor table = new(new TensorShape(1, 4), DType.I32);
        ((ReadOnlySpan<int>)[3, 0, 2, 1]).CopyTo(table.AsSpan<int>());
        AttentionCall contiguous = AttentionCall.FromDecodeWithLengths(output, query, keys, keys, [50], true, 0.125f);
        AttentionCall paged = AttentionCall.FromPagedDecodeWithLengths(output, query, keys, keys, new AttentionKvPages(table, 16, 3), [50], true, 0.125f);
        Assert.Equal("flash.decode.lengths", backend.PlanAttention(in contiguous).RowId);
        Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(in paged).RowId);
    }

    private static Tensor Filled(TensorShape shape, Random random)
    {
        Tensor tensor = new(shape, DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = random.NextSingle() * 2f - 1f;
        return tensor;
    }
}
