using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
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
    public void Cpu_CachedDecode_AfterReset_StartsFromTheFirstPosition()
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
        AssertClose(model.Hidden(ids[..20]), again, 20);
    }

    [Fact]
    public void Cpu_ExpertResidency_SecondPassHitsEveryExpertTheFirstUploaded()
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, "tiny_sparse");
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu, expertBudgetBytes: 1L << 30);

        float[] first = model.Hidden(ids);
        Qwen4ExpertResidency.Counters afterFirst = model.ExpertCounters;
        float[] second = model.Hidden(ids);
        Qwen4ExpertResidency.Counters afterSecond = model.ExpertCounters;

        Assert.True(afterFirst.Misses > 0, "the first pass routed no expert");
        Assert.Equal(afterFirst.Misses, afterSecond.Misses);
        Assert.True(afterSecond.Hits - afterFirst.Hits > 0, "the second pass hit no resident expert");
        Assert.Equal(0, afterSecond.Evictions);
        Assert.Equal(first, second);
    }

    [Fact]
    public void Cpu_ExpertResidency_ZeroBudget_ReleasesEveryExpertAfterItsLayer()
    {
        using IBackend cpu = new CpuBackend();
        string dir = Path.Combine(FixtureRoot, "tiny_sparse");
        int[] ids = SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), cpu, expertBudgetBytes: 0);

        model.Hidden(ids);
        Qwen4ExpertResidency.Counters stats = model.ExpertCounters;

        Assert.Equal(0, stats.Hits);
        Assert.Equal(stats.Misses, stats.Evictions);
        Assert.Equal(0, stats.ResidentExperts);
        Assert.Equal(0, stats.ResidentBytes);
    }

    /// <summary>Runs <paramref name="ids"/> in the given chunks through one carried state, and checks each row's hidden state and logits
    /// against the one-shot full recompute.</summary>
    internal static void AssertCachedMatchesFull(Qwen4Model model, int[] ids, int[] chunks)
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
            AssertClose(fullHidden[(at * d)..((at + size) * d)], rows, size);
            float[] logits = model.Project(rows, size);
            AssertFiniteClose(fullLogits[(at * vocab)..((at + size) * vocab)], logits, $"logits at {at}..{at + size - 1}");
            at += size;
        }
        Assert.Equal(ids.Length, st.Length);
    }

    private static void AssertClose(float[] want, float[] got, int rows) => AssertFiniteClose(want, got, $"hidden rows (of {rows})");

    private static void AssertFiniteClose(float[] want, float[] got, string what)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"{what}: value {i} is {got[i]}");
            worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        }
        Assert.True(worst <= Tolerance, $"{what}: max |cached - full| = {worst} exceeds {Tolerance}");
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
