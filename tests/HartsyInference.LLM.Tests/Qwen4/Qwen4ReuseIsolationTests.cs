using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Conversation reuse (<see cref="Qwen4SsmModel.ReusePrefix"/>) keeps conversations apart: a conversation B that shares only a
/// prefix (a system prompt) with the held conversation A gives, on the CPU, the same logits to the bit as a model that never saw A, over its
/// prompt and every step of a forced continuation. Covered with shared prefixes shorter and longer than <see cref="Qwen4SsmModel.MarkLead"/>,
/// B shorter and longer than A, the selection budget passed (pending rows and pooled indexer keys live) or not, on both selection routes,
/// A grown in place, A ending in a tool round or a regenerated reply, A starting with an image, and B going back to one of A's marks.</summary>
public sealed class Qwen4ReuseIsolationTests
{
    private const string Key = "tenant|model";
    private const int ReplyLimit = 8;

    private static string PleDir => Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple", "model");

    private static Qwen4SsmModel Open(IBackend cpu, int budget, int reserve, bool hostSelection)
    {
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(PleDir, "config.json"))).NumLayers;
        Qwen4Model trunk = Qwen4Model.Load(PleDir, LlmPlacement.Single(cpu, layers), new Qwen4LoadOptions { ReservedContextTokens = reserve },
            cfg => cfg with { IndexerBudget = budget });
        trunk.HostSelection = hostSelection;
        return Qwen4SsmModel.ForTrunkForTest(trunk);
    }

    private static int[] RandomIds(Random random, int count, int vocab) => [.. Enumerable.Range(0, count).Select(_ => random.Next(3, vocab))];

    private static int Argmax(float[] logits)
    {
        int best = 0;
        for (int v = 1; v < logits.Length; v++)
            if (logits[v] > logits[best]) best = v;
        return best;
    }

    /// <summary>One request: the reuse decision, the prompt's logits, then <paramref name="forced"/> fed one at a time (each step's logits),
    /// or <paramref name="greedy"/> greedy tokens when no forced tokens are given. Returns every logits row; the ids fed land in
    /// <paramref name="fed"/>.</summary>
    private static List<float[]> Request(Qwen4SsmModel model, IBackend cpu, int[] prompt, out int kept, int[]? forced = null, int greedy = 0,
        List<int>? fed = null)
    {
        kept = model.ReusePrefix(prompt, ReplyLimit, Key);
        List<float[]> rows = [model.ForwardLastLogits(cpu, prompt[kept..])];
        int steps = forced?.Length ?? greedy;
        for (int i = 0; i < steps; i++)
        {
            int next = forced is not null ? forced[i] : Argmax(rows[^1]);
            fed?.Add(next);
            rows.Add(model.ForwardLastLogits(cpu, [next]));
        }
        return rows;
    }

    /// <summary>Conversation A over several requests, the way a chat client sends them: the first message, a tool round on top of the reply,
    /// optionally the last reply regenerated, optionally a last request that ends right after a short tool result.</summary>
    private static void RunConversationA(Qwen4SsmModel model, IBackend cpu, int[] first, Random random, bool regenerate, bool endInToolRound)
    {
        List<int> held = [.. first];
        Request(model, cpu, first, out _, greedy: 6, fed: held);
        int[] second = [.. held, .. RandomIds(random, 20, model.VocabSize)];
        held = [.. second];
        Request(model, cpu, second, out int kept, greedy: 6, fed: held);
        Assert.Equal(first.Length + 6, kept);
        if (regenerate)
        {
            Request(model, cpu, second, out int back, greedy: 6);
            // The host selection route cannot go back once the indexer is live (CanRollBack); it starts over, which is a reset too.
            Assert.True((back > 0 || model.Trunk.HostSelection) && back < second.Length, $"the regenerate went back to {back}");
        }
        if (endInToolRound)
        {
            int[] third = [.. held, .. RandomIds(random, 5, model.VocabSize)];
            Request(model, cpu, third, out _);
        }
    }

    [Theory]
    // shared, A's first message, B's prompt, selection budget, host selection, regenerate, end in a tool round
    [InlineData(0, 300, 40, 4096, false, false, false)]
    [InlineData(5, 300, 40, 4, false, false, false)]       // shared prefix shorter than MarkLead; selection live in A
    [InlineData(5, 300, 40, 4, true, false, false)]        // the host selection route
    [InlineData(50, 300, 400, 4, false, false, true)]      // B longer than A; A ends in a tool round
    [InlineData(50, 300, 400, 4096, false, true, false)]   // A's last reply regenerated
    [InlineData(200, 260, 230, 4, false, true, true)]      // a long shared prefix (below A's first mark at 244)
    [InlineData(200, 260, 600, 4096, false, false, true)]
    [InlineData(200, 260, 600, 4, true, true, false)]
    public void Cpu_AConversationSharingOnlyAPrefix_EqualsAFreshModel(int shared, int aFirst, int bLength, int budget, bool hostSelection,
        bool regenerate, bool endInToolRound)
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel reused = Open(cpu, budget, reserve: 0, hostSelection);
        using Qwen4SsmModel fresh = Open(cpu, budget, reserve: 0, hostSelection);
        Random random = new(shared * 31 + aFirst + bLength);
        int[] system = RandomIds(random, shared, reused.VocabSize);
        int[] a = [.. system, .. RandomIds(random, aFirst - shared, reused.VocabSize)];
        int[] b = [.. system, .. RandomIds(random, bLength - shared, reused.VocabSize)];
        int[] forced = RandomIds(random, 12, reused.VocabSize);
        RunConversationA(reused, cpu, a, random, regenerate, endInToolRound);

        List<float[]> got = Request(reused, cpu, b, out int kept, forced);
        Assert.Equal(0, kept);
        Assert.StartsWith("dropped the held conversation", reused.LastReuseNote);
        List<float[]> want = Request(fresh, cpu, b, out int freshKept, forced);
        Assert.Equal(0, freshKept);
        AssertSameRows(want, got);
    }

    /// <summary>A grown in place past the context it was sized for (a load reserve it outgrows on its second turn), then B.</summary>
    [Fact]
    public void Cpu_AfterAConversationGrownInPlace_ANewOneEqualsAFreshModel()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel reused = Open(cpu, budget: 4, reserve: 128, hostSelection: false);
        using Qwen4SsmModel fresh = Open(cpu, budget: 4, reserve: 128, hostSelection: false);
        Random random = new(11);
        int[] system = RandomIds(random, 30, reused.VocabSize);
        int[] a = [.. system, .. RandomIds(random, 70, reused.VocabSize)];
        List<int> held = [.. a];
        Request(reused, cpu, a, out _, greedy: 6, fed: held);
        int[] second = [.. held, .. RandomIds(random, 120, reused.VocabSize)];
        Request(reused, cpu, second, out int kept, greedy: 6);
        Assert.Equal(held.Count, kept);
        Assert.Contains("grew the attention caches", reused.LastReuseNote);

        int[] b = [.. system, .. RandomIds(random, 60, reused.VocabSize)];
        int[] forced = RandomIds(random, 12, reused.VocabSize);
        List<float[]> got = Request(reused, cpu, b, out int bKept, forced);
        Assert.Equal(0, bKept);
        AssertSameRows(Request(fresh, cpu, b, out _, forced), got);
    }

    /// <summary>A began with an image (its rows are not text ids), then B, a text conversation with the same leading ids.</summary>
    [Fact]
    public void Cpu_AfterAnImageConversation_ATextOneEqualsAFreshModel()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel reused = Open(cpu, budget: 4, reserve: 0, hostSelection: false);
        using Qwen4SsmModel fresh = Open(cpu, budget: 4, reserve: 0, hostSelection: false);
        Random random = new(12);
        const int ImageToken = 2, Placeholders = 6;
        int[] system = RandomIds(random, 20, reused.VocabSize);
        int[] a = [.. system, .. Enumerable.Repeat(ImageToken, Placeholders), .. RandomIds(random, 30, reused.VocabSize)];
        int hidden = reused.Trunk.Config.HiddenSize;
        float[] imageRows = [.. Enumerable.Range(0, Placeholders * hidden).Select(_ => (float)(random.NextDouble() - 0.5))];
        int[] positions = new int[3 * a.Length];
        for (int axis = 0; axis < 3; axis++)
            for (int i = 0; i < a.Length; i++) positions[axis * a.Length + i] = i;
        float[] logits = reused.PrefillWithImages(a, ImageToken, imageRows, positions, ReplyLimit);
        for (int i = 0; i < 6; i++) logits = reused.ForwardLastLogits(cpu, [Argmax(logits)]);

        int[] b = [.. system, .. RandomIds(random, 50, reused.VocabSize)];
        int[] forced = RandomIds(random, 12, reused.VocabSize);
        List<float[]> got = Request(reused, cpu, b, out int kept, forced);
        Assert.Equal(0, kept);
        AssertSameRows(Request(fresh, cpu, b, out _, forced), got);
    }

    /// <summary>B shares with A more than A's first mark (an edited first message, or a client that re-sends the opening turn with a
    /// different ending): the state goes back to that mark and keeps it. B then equals a fresh model that ran the same passes (the mark's
    /// prefix, then the rest), so nothing past the mark (A's later rows, recurrent state, n-gram history, indexer keys) reaches B. The host
    /// selection route cannot go back once its indexer is live (<see cref="Qwen4Model.CanRollBack"/>): with budget 4 it starts over.</summary>
    [Theory]
    // selection budget, host selection, A's first message, shared tokens past A's first mark, B's tokens after the shared prefix
    [InlineData(4096, false, 60, 4, 40)]
    [InlineData(4, false, 60, 4, 40)]
    [InlineData(4096, true, 60, 4, 40)]    // the host route going back to a mark (indexer not live)
    [InlineData(4, true, 60, 4, 40)]       // the host route with its indexer live: no rollback, a new state
    [InlineData(4, false, 260, 6, 300)]    // a 250-token shared prefix of a 260-token first message; B longer than A
    [InlineData(4096, false, 260, 6, 300)]
    public void Cpu_AConversationGoingBackToAMarkOfAnother_EqualsAFreshModelOverTheSamePasses(int budget, bool hostSelection, int aFirst,
        int pastMark, int bRest)
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel reused = Open(cpu, budget, reserve: 0, hostSelection);
        using Qwen4SsmModel fresh = Open(cpu, budget, reserve: 0, hostSelection);
        Random random = new(13 + budget + aFirst);
        int[] a = RandomIds(random, aFirst, reused.VocabSize);
        RunConversationA(reused, cpu, a, random, regenerate: false, endInToolRound: true);
        int markLength = a.Length - Qwen4SsmModel.MarkLead;
        Assert.Contains(markLength, reused.MarkLengths);

        int[] b = [.. a[..(markLength + pastMark)], .. RandomIds(random, bRest, reused.VocabSize)];
        int[] forced = RandomIds(random, 12, reused.VocabSize);
        List<float[]> got = Request(reused, cpu, b, out int kept, forced);
        Assert.Equal(hostSelection && budget < aFirst ? 0 : markLength, kept);

        // The control runs the mark's prefix as its own request first, so its passes are the reused model's.
        if (kept > 0) Request(fresh, cpu, b[..kept], out _);
        else fresh.ResetState();
        AssertSameRows(Request(fresh, cpu, b, out int freshKept, forced), got);
        Assert.Equal(kept, freshKept);
    }

    private static void AssertSameRows(List<float[]> want, List<float[]> got)
    {
        Assert.Equal(want.Count, got.Count);
        for (int i = 0; i < want.Count; i++)
            Assert.True(want[i].AsSpan().SequenceEqual(got[i]), $"logits row {i} of {want.Count} differ from the fresh model's");
    }
}
