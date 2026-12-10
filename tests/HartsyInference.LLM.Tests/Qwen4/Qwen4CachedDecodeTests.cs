using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Cached decode against the full recompute: a sequence run in chunks, each chunk carrying the per-layer state of the rows
/// before it, must give every row's hidden state and logits within 1e-3 of the one-shot full recompute over the whole sequence.
/// The sequence is the fixture's ids repeated to 40 tokens, so the sparse indexer's groups complete and its budget selects.</summary>
public sealed class Qwen4CachedDecodeTests
{
    private const float Tolerance = 1e-3f;
    private const int SequenceLength = 40;

    internal static readonly string FixtureRoot = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Theory]
    [InlineData("tiny", "prefill-then-decode")]
    [InlineData("tiny", "one-token-at-a-time")]
    [InlineData("tiny", "uneven-chunks")]
    [InlineData("tiny_ple", "prefill-then-decode")]
    [InlineData("tiny_ple", "uneven-chunks")]
    [InlineData("tiny_sparse", "prefill-then-decode")]
    [InlineData("tiny_sparse", "one-token-at-a-time")]
    [InlineData("tiny_sparse", "uneven-chunks")]
    public void Cpu_F32_CachedDecode_MatchesFullRecompute(string fixture, string plan)
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, fixture);
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        AssertCachedMatchesFull(model, ids, ChunksFor(plan, ids.Length));
    }

    [Fact]
    public void Cpu_CachedDecode_FreshState_ReproducesThePrefix()
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, "tiny_sparse");
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        using Qwen4DecodeState st = model.NewState();
        model.Advance(st, ids[..20], null);

        // A fresh state given the same prefix reproduces the first pass: nothing from the old state leaks into the new one.
        using Qwen4DecodeState fresh = model.NewState();
        float[] again = model.Advance(fresh, ids[..20], null);
        AssertClose(model.Hidden(ids[..20]), again, 20, Tolerance);
    }

    /// <summary>The placement planner charges <see cref="Qwen4Config.AttentionCacheBytesPerToken"/> per token for each full-attention layer;
    /// that must be what the attention cache allocates per row, and the Gated DeltaNet layers must have no such cache.</summary>
    [Fact]
    public void Cpu_AttentionCache_BytesPerRow_MatchThePlannerCharge()
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, "tiny");
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        using Qwen4DecodeState st = model.NewState();
        model.Advance(st, ids[..10], null);
        model.Advance(st, ids[10..11], null);

        long perToken = Qwen4Config.AttentionCacheBytesPerToken(model.Config.NumKvHeads, model.Config.HeadDim);
        int attention = 0;
        for (int i = 0; i < st.Layers.Length; i++)
        {
            Qwen4AttentionCache? cache = st.Layers[i].Attention;
            Assert.Equal(model.Config.IsLinear(i), cache is null);
            if (cache is null) continue;
            attention++;
            long rows = cache.Keys.Shape[2];
            Assert.Equal(rows, cache.Values.Shape[2]);
            long bytes = Tensor.ComputeByteSize(cache.Keys.Shape, cache.Keys.DType) + Tensor.ComputeByteSize(cache.Values.Shape, cache.Values.DType);
            Assert.Equal(perToken * rows, bytes);
        }
        Assert.True(attention > 0, "the fixture has no full-attention layer");
    }

    /// <summary>A captured step is re-captured when its key changes, so the key must change whenever an attention cache moves and stay put
    /// otherwise.</summary>
    [Fact]
    public void Cpu_StepGraphKey_ChangesExactlyWhenACacheGrows()
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, "tiny");
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        using Qwen4DecodeState st = model.NewState();
        int layers = model.Config.NumLayers;

        model.Advance(st, ids[..2], null);
        int first = model.Generations(st, 0, layers).Key;
        model.Advance(st, ids[2..3], null);
        Assert.Equal(first, model.Generations(st, 0, layers).Key);
        // Past the 64-row first allocation every attention cache doubles and moves.
        model.Advance(st, [.. Enumerable.Range(0, 64).Select(i => ids[i % ids.Length])], null);
        Assert.True(model.Generations(st, 0, layers).Key > first);
    }

    /// <summary>A prefill longer than one pass runs as even passes; its rows and per-layer streams must match the one-pass run.</summary>
    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void Cpu_Prefill_SplitIntoPasses_MatchesOnePass(string fixture)
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, fixture);
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        float[] onePass = model.Hidden(ids);
        float[][] onePassStreams = model.Streams(ids);

        model.MaxPassRows = 7;   // 40 rows: six passes of seven rows or fewer
        using Qwen4DecodeState st = model.NewState();
        List<float[]> streams = [];
        float[] split = model.Advance(st, ids, streams);

        Assert.Equal(ids.Length, st.Length);
        AssertClose(onePass, split, ids.Length, Tolerance);
        Assert.Equal(onePassStreams.Length, streams.Count);
        for (int i = 0; i < streams.Count; i++) AssertFiniteClose(onePassStreams[i], streams[i], $"layer {i} stream", Tolerance);
    }

    /// <summary>The pass size keeps the attention mask (pass rows times every row) inside its budget at the lengths where a one-pass
    /// prefill overflowed the array limit (about 46,000 tokens), and leaves a prompt of up to 4,096 tokens as one pass.</summary>
    [Theory]
    [InlineData(0, 40)]
    [InlineData(0, 4_096)]
    [InlineData(0, 4_097)]
    [InlineData(0, 48_000)]
    [InlineData(0, 262_143)]
    [InlineData(200_000, 60_000)]
    public void PassRows_KeepsTheAttentionMaskWithinItsBudget(int start, int count)
    {
        int rows = Qwen4Model.PassRows(start, count, int.MaxValue);

        Assert.True(rows >= 1);
        Assert.True((long)rows * (start + count) <= Qwen4Model.PassMaskElements, $"{rows} rows x {start + count} rows is past the mask budget");
        Assert.Equal(start == 0 && count <= 4_096, count <= rows);
    }

    /// <summary>A prompt past 46,340 tokens: as one pass its attention mask (prompt times prompt) wraps the array length negative and the
    /// forward throws <see cref="OverflowException"/> (the 500 a 48,000-token API request got). In passes it runs to the end.</summary>
    [Fact]
    [Trait("Category", "Slow")]
    public void Cpu_Prefill_PastTheOnePassMaskLimit_RunsToTheEnd()
    {
        const int Tokens = 46_400;
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, "tiny");
        int[] fixtureIds = Qwen4EngineParityTests.ReadIds(dir);
        int[] ids = [.. Enumerable.Range(0, Tokens).Select(i => fixtureIds[i % fixtureIds.Length])];
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        using Qwen4DecodeState st = model.NewState();

        float[] hidden = model.Advance(st, ids, null);

        Assert.Equal(Tokens, st.Length);
        Assert.Equal(Tokens * model.Config.HiddenSize, hidden.Length);
        Assert.All(hidden[^model.Config.HiddenSize..], v => Assert.True(float.IsFinite(v)));
    }

    [Fact]
    public void Cpu_Advance_PastTheContext_IsRefusedBeforeTheStateChanges()
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, "tiny");
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        model.ContextLimit = 12;
        using Qwen4DecodeState st = model.NewState();
        model.Advance(st, ids[..10], null);

        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => model.Advance(st, ids[10..13], null));
        Assert.Contains("past this model's context of 12", ex.Message);

        // The refusal came before any row ran: the state is whole and takes the rows that do fit.
        Assert.False(st.Faulted);
        Assert.Equal(10, st.Length);
        model.Advance(st, ids[10..12], null);
        Assert.Equal(12, st.Length);
    }

    [Fact]
    public void Cpu_Advance_OnAFaultedState_ThrowsUntilANewState()
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, "tiny");
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu);
        using Qwen4DecodeState st = model.NewState();
        model.Advance(st, ids[..8], null);
        st.Faulted = true;

        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => model.Advance(st, ids[8..9], null));
        Assert.Contains("faulted", ex.Message);

        // A new state continues normally: the fault is per-state, not per-model.
        using Qwen4DecodeState fresh = model.NewState();
        model.Advance(fresh, ids[..9], null);
        Assert.Equal(9, fresh.Length);
    }

    /// <summary>Runs <paramref name="ids"/> in the given chunks through one carried state, and checks each row's hidden state and logits
    /// against the one-shot full recompute, within <paramref name="tolerance"/> (1e-3 unless the quantized kernel routes differ by row count).</summary>
    internal static void AssertCachedMatchesFull(Qwen4Model model, int[] ids, int[] chunks, float tolerance = Tolerance)
    {
        Assert.Equal(ids.Length, chunks.Sum());
        float[] fullHidden = model.Hidden(ids);
        float[] fullLogits = model.Logits(ids);
        int d = model.Config.HiddenSize, vocab = model.Config.VocabSize;
        using Qwen4DecodeState st = model.NewState();
        int at = 0;
        foreach (int size in chunks)
        {
            int[] chunk = ids[at..(at + size)];
            float[] rows = model.Advance(st, chunk, null);
            AssertClose(fullHidden[(at * d)..((at + size) * d)], rows, size, tolerance);
            float[] logits = model.Project(rows, size);
            AssertFiniteClose(fullLogits[(at * vocab)..((at + size) * vocab)], logits, $"logits at {at}..{at + size - 1}", tolerance);
            at += size;
        }
        Assert.Equal(ids.Length, st.Length);
    }

    private static void AssertClose(float[] want, float[] got, int rows, float tolerance) => AssertFiniteClose(want, got, $"hidden rows (of {rows})", tolerance);

    private static void AssertFiniteClose(float[] want, float[] got, string what, float tolerance)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"{what}: value {i} is {got[i]}");
            worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        }
        Assert.True(worst <= tolerance, $"{what}: max |cached - full| = {worst} exceeds {tolerance}");
    }

    internal static int[] SequenceOf(int[] fixtureIds) =>
        Enumerable.Range(0, SequenceLength).Select(i => fixtureIds[i % fixtureIds.Length]).ToArray();

    /// <summary>The chunk sizes of a plan: the prefill then single decode steps, one token at a time, or uneven chunks.</summary>
    internal static int[] ChunksFor(string plan, int length)
    {
        switch (plan)
        {
            case "prefill-then-decode":
                return new[] { length / 2 }.Concat(Enumerable.Repeat(1, length - length / 2)).ToArray();
            case "one-token-at-a-time":
                return Enumerable.Repeat(1, length).ToArray();
            case "uneven-chunks":
                return new[] { 1, 3, 7, 2 }.Concat(Enumerable.Repeat(1, length - 13)).ToArray();
            default:
                throw new ArgumentOutOfRangeException(nameof(plan), plan, "Unknown chunk plan.");
        }
    }
}
