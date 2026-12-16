using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>CUDA row <c>flash.prefill.lengths.paged</c> (F.11): one-row sequences over shared pages, lines of distinct pages that
/// overlap as a sparse selection's do, against the host reference and against the per-row F32 row (F.10) for the same call.
/// Tolerance, fixed before the kernel ran: every output within 4e-3 of the host reference and of F.10 (queries, keys, values and
/// probabilities are rounded to F16 for the tensor cores; inputs are uniform in [-1, 1]). Buffer rows no sequence reads hold NaN,
/// so a read of any of them (a page's slots past every reader's length included) shows.</summary>
[Trait("Category", "GpuIntegration")]
[Collection("AttentionSemantics")]
public sealed class PagedPrefillGpuTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private const float Tolerance = 4e-3f;

    /// <summary>The block row's module; on an SM 8.0 card with it built the row must load, so a load failure fails rather than skips.</summary>
    internal const string PtxFile = "flash_attn_paged_prefill_f16.ptx";

    private const string NotLoaded = PtxFile + " is built and the card is SM 8.0 or newer, but the block row did not load.";

    public static TheoryData<int, int, int, int, int, int> Shapes => new()
    {
        // sequences, heads, kv heads, head dim, page size, pages per line
        { 64, 16, 2, 256, 4, 33 },     // Qwen4: 16 query heads over 2, head dim 256, groups of 4; four whole blocks
        { 37, 16, 2, 256, 4, 17 },     // a short last block
        { 100, 8, 2, 128, 16, 9 },     // head dim 128, group 4, pages of 16
        { 16, 16, 2, 256, 4, 129 },    // one block, long lines
        { 48, 16, 2, 256, 8, 17 },     // pages of 8 (four to a 32-key tile)
        { 40, 8, 4, 128, 32, 5 },      // pages of 32 (one tile each), group 2
        { 33, 4, 4, 128, 8, 9 },       // group 1, a one-row last block
    };

    [CudaKernelTheory(PtxFile)]
    [MemberData(nameof(Shapes))]
    public void TheBlockRowMatchesTheHostReferenceAndThePerRowRow(int sequences, int heads, int kvHeads, int dim, int pageSize, int line)
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Assert.True(backend.PagedPrefillServedForTest(dim, heads / kvHeads), NotLoaded);
        int pool = 3 * line + 8;
        Random random = new(5);
        using Tensor keys = Filled(new TensorShape(1, kvHeads, pool * pageSize, dim), random);
        using Tensor values = Filled(keys.Shape, random);
        using Tensor query = Filled(new TensorShape(sequences, heads, 1, dim), random);
        using Tensor table = new(new TensorShape(sequences, line), DType.I32);
        int[] lengths = Selections(table.AsSpan<int>(), sequences, line, pool, pageSize, random, out bool[] read);
        for (int h = 0; h < kvHeads; h++)
            for (int slot = 0; slot < read.Length; slot++)
                if (!read[slot])
                {
                    keys.AsSpan<float>().Slice((h * read.Length + slot) * dim, dim).Fill(float.NaN);
                    values.AsSpan<float>().Slice((h * read.Length + slot) * dim, dim).Fill(float.NaN);
                }
        AttentionKvPages pages = new(table, pageSize, pool - 1) { DistinctPages = true };
        float scale = 1f / MathF.Sqrt(dim);
        using Tensor result = new(new TensorShape(sequences, 1, heads * dim), DType.F32);
        using Tensor expected = new(result.Shape, DType.F32);
        using Tensor perRow = new(result.Shape, DType.F32);
        AttentionCall call = AttentionCall.FromPagedDecodeWithLengths(result, query, keys, values, pages, lengths, causal: true, scale);
        AttentionHostReference.Run(call with { Output = call.Output with { Storage = expected } });

        using (AttentionEvidenceSession evidence = AttentionEvidence.Begin(64))
        {
            backend.Attention(in call);
            backend.Sync();
            Assert.Equal("flash.prefill.lengths.paged",
                Assert.Single(evidence.Snapshot(), e => e.Kind == AttentionEvidenceKind.Execution).Implementation);
        }
        KnobStore.Set(EngineKnobs.PagedPrefillF16, false);
        try
        {
            AttentionCall rows = call with { Output = call.Output with { Storage = perRow } };
            Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(in rows).RowId);
            backend.Attention(in rows);
            backend.Sync();
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.PagedPrefillF16);
        }
        ReadOnlySpan<float> want = expected.AsReadOnlySpan<float>(), got = result.AsReadOnlySpan<float>(), f10 = perRow.AsReadOnlySpan<float>();
        float worst = 0, worstRow = 0;
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"output {i} is {got[i]}");
            worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
            worstRow = MathF.Max(worstRow, MathF.Abs(f10[i] - got[i]));
        }
        output.WriteLine($"max difference: {worst} against the host reference, {worstRow} against F.10");
        Assert.True(worst <= Tolerance, $"against the host reference: {worst}");
        Assert.True(worstRow <= Tolerance, $"against the per-row row: {worstRow}");
        // An empty sequence writes zeros.
        int empty = Array.IndexOf(lengths, 0);
        if (empty >= 0) Assert.All(got.Slice(empty * heads * dim, heads * dim).ToArray(), v => Assert.Equal(0f, v));
    }

    /// <summary>The row takes only what it can: a call that does not state distinct pages, names an LSE, has fewer than 16 sequences, an F16
    /// or BF16 cache or a group of more than 8 query heads stays on F.10.</summary>
    [CudaKernelFact(PtxFile)]
    public void ACallItCannotTakeStaysOnThePerRowRow()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Assert.True(backend.PagedPrefillServedForTest(256, 8), NotLoaded);
        Random random = new(3);
        using Tensor keys = Filled(new TensorShape(1, 2, 256, 256), random);
        using Tensor query = Filled(new TensorShape(32, 16, 1, 256), random);
        using Tensor result = new(new TensorShape(32, 1, 16 * 256), DType.F32);
        using Tensor lse = new(new TensorShape(32, 16, 1), DType.F32);
        using Tensor table = new(new TensorShape(32, 4), DType.I32);
        int[] lengths = new int[32];
        for (int b = 0; b < 32; b++)
        {
            for (int p = 0; p < 4; p++) table.AsSpan<int>()[b * 4 + p] = p * 3 + b % 3;
            lengths[b] = 13;
        }
        AttentionKvPages distinct = new(table, 4, 63) { DistinctPages = true };
        AttentionCall call = AttentionCall.FromPagedDecodeWithLengths(result, query, keys, keys, distinct, lengths, true, 0.0625f);
        Assert.Equal("flash.prefill.lengths.paged", backend.PlanAttention(in call).RowId);
        Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(call with { KvPages = distinct with { DistinctPages = false } }).RowId);
        Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(call with { Lse = lse }).RowId);
        // numerics.sdpaNoF16 turns F16 attention off everywhere, this row included.
        KnobStore.Set(EngineKnobs.SdpaNoF16, true);
        try
        {
            Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(in call).RowId);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.SdpaNoF16);
        }
        using Tensor few = Filled(new TensorShape(8, 16, 1, 256), random);
        using Tensor fewOut = new(new TensorShape(8, 1, 16 * 256), DType.F32);
        using Tensor fewTable = new(new TensorShape(8, 4), DType.I32);
        table.AsReadOnlySpan<int>()[..32].CopyTo(fewTable.AsSpan<int>());
        AttentionCall small = AttentionCall.FromPagedDecodeWithLengths(fewOut, few, keys, keys, new AttentionKvPages(fewTable, 4, 63) { DistinctPages = true },
            lengths[..8], true, 0.0625f);
        Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(in small).RowId);

        // A half-precision cache: the row stages F32 pages only.
        foreach (DType half in new[] { DType.F16, DType.BF16 })
        {
            using Tensor halfKeys = new(keys.Shape, half);
            AttentionCall halfCache = AttentionCall.FromPagedDecodeWithLengths(result, query, halfKeys, halfKeys, distinct, lengths, true, 0.0625f);
            Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(in halfCache).RowId);
        }
        // 32 query heads over 2 KV heads: a group of 16, past the one warp per query head of a block.
        using Tensor wide = Filled(new TensorShape(32, 32, 1, 256), random);
        using Tensor wideOut = new(new TensorShape(32, 1, 32 * 256), DType.F32);
        AttentionCall wideGroup = AttentionCall.FromPagedDecodeWithLengths(wideOut, wide, keys, keys, distinct, lengths, true, 0.0625f);
        Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(in wideGroup).RowId);
    }

    /// <summary>The union kernel's admission bound holds on the device: at the most pages it admits, the kernel launches (its static shared
    /// memory, that block's 16-byte alignment and the page bitmap within the default per-block limit) and lists the block's pages; one
    /// page more is refused, and a cache that large plans to F.10 while one at the bound plans to F.11.</summary>
    [CudaKernelFact(PtxFile)]
    public void TheUnionKernelLaunchesAtTheMostPagesItAdmits_AndABiggerCacheStaysOnThePerRowRow()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        Assert.True(backend.PagedPrefillServedForTest(256, 8), NotLoaded);
        const int pageSize = 4;
        (int most, bool nextRefused, int[] listed) = backend.PagedUnionEdgeForTest(pageSize);
        output.WriteLine($"the union kernel admits {most:N0} pages ({most * pageSize:N0} tokens at page size {pageSize})");
        Assert.True(most >= 32);
        Assert.True(nextRefused);
        Assert.Equal(Enumerable.Range(0, 16), listed);

        Random random = new(5);
        using Tensor query = Filled(new TensorShape(32, 16, 1, 256), random);
        using Tensor result = new(new TensorShape(32, 1, 16 * 256), DType.F32);
        using Tensor table = new(new TensorShape(32, 4), DType.I32);
        for (int b = 0; b < 32; b++)
            for (int p = 0; p < 4; p++) table.AsSpan<int>()[b * 4 + p] = p * 3 + b % 3;
        int[] lengths = Enumerable.Repeat(13, 32).ToArray();
        AttentionKvPages distinct = new(table, pageSize, 63) { DistinctPages = true };
        // Caches of the size alone: the planner reads their shapes, and a host tensor allocates only when it is first read.
        using Tensor atBound = new(new TensorShape(1, 2, (long)most * pageSize, 256), DType.F32);
        using Tensor pastBound = new(new TensorShape(1, 2, (long)(most + 32) * pageSize, 256), DType.F32);
        AttentionCall fits = AttentionCall.FromPagedDecodeWithLengths(result, query, atBound, atBound, distinct, lengths, true, 0.0625f);
        AttentionCall past = AttentionCall.FromPagedDecodeWithLengths(result, query, pastBound, pastBound, distinct, lengths, true, 0.0625f);
        Assert.Equal("flash.prefill.lengths.paged", backend.PlanAttention(in fits).RowId);
        Assert.Equal("flash.decode.lengths.paged", backend.PlanAttention(in past).RowId);
    }

    /// <summary>Lines shaped like a sparse selection's: each row keeps most of a shared set of pages (a few swapped for others), sorted,
    /// then its own page past them. Most rows read their whole line with a partial own page; some stop inside a selected page; one reads
    /// nothing. Returns the lengths and which buffer rows any sequence reads.</summary>
    private static int[] Selections(Span<int> entries, int sequences, int line, int pool, int pageSize, Random random, out bool[] read)
    {
        int ownBase = pool - 4;
        List<int> shared = [.. Enumerable.Range(0, ownBase).OrderBy(_ => random.Next()).Take(line - 1)];
        int[] lengths = new int[sequences];
        read = new bool[pool * pageSize];
        for (int b = 0; b < sequences; b++)
        {
            List<int> mine = [.. shared];
            for (int swap = 0; swap < 2 && mine.Count > 0; swap++)
            {
                int replacement = random.Next(ownBase);
                if (!mine.Contains(replacement)) mine[random.Next(mine.Count)] = replacement;
            }
            mine.Sort();
            mine.Add(ownBase + b % 4);
            for (int p = 0; p < line; p++) entries[b * line + p] = mine[p];
            lengths[b] = b == 5 ? 0
                : b % 7 == 3 ? random.Next(1, (line - 1) * pageSize)
                : (line - 1) * pageSize + random.Next(1, pageSize + 1);
            for (int r = 0; r < lengths[b]; r++) read[entries[b * line + r / pageSize] * pageSize + r % pageSize] = true;
        }
        return lengths;
    }

    private static Tensor Filled(TensorShape shape, Random random)
    {
        Tensor tensor = new(shape, DType.F32);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = random.NextSingle() * 2f - 1f;
        return tensor;
    }
}
