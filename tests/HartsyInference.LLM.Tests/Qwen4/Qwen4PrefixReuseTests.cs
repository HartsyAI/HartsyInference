using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A follow-up turn that goes back to the end of the last prompt (<see cref="Qwen4Model.Mark"/>, <see cref="Qwen4Model.TryRollBack"/>)
/// and prefills only its new tokens gives, on the CPU, the same hidden rows to the bit as a fresh state that ran the same passes: the
/// prompt, then the new tokens. Covered before the selection budget, past it (the device indexer's keys and pooled groups cut back), and
/// across a group cut short; a reply that made the indexer go live after the mark cannot go back, and says so.</summary>
public sealed class Qwen4PrefixReuseTests
{
    private static string ModelDir => Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_sparse", "model");

    private static int[] Ids(int length, int seed)
    {
        int[] fixture = Qwen4EngineParityTests.ReadIds(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_sparse"));
        return [.. Enumerable.Range(0, length).Select(i => fixture[(i * 7 + seed + i / fixture.Length) % fixture.Length])];
    }

    [Theory]
    [InlineData(64, 18, 9, 13)]   // no selection: every key visible throughout
    [InlineData(4, 18, 9, 13)]    // past the budget before the mark: the device indexer goes back with the rows
    [InlineData(8, 17, 10, 7)]    // the mark falls inside a group (17 = 4 * 4 + 1)
    public void Cpu_GoingBackToThePrompt_EqualsAFreshRun(int budget, int prompt, int reply, int follow)
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(ModelDir, cpu, cfg => cfg with { IndexerBudget = budget });
        model.HostSelection = false;
        int[] first = Ids(prompt, 0), generated = Ids(reply, 3), next = Ids(follow, 5);

        using Qwen4DecodeState reused = model.NewState();
        model.Advance(reused, first, null);
        using Qwen4Model.StateMark mark = model.Mark(reused);
        foreach (int id in generated) model.Advance(reused, [id], null);
        Assert.True(model.TryRollBack(reused, mark));
        Assert.Equal(prompt, reused.Length);
        float[] got = model.Advance(reused, next, null);

        using Qwen4DecodeState fresh = model.NewState();
        model.Advance(fresh, first, null);
        float[] want = model.Advance(fresh, next, null);
        Assert.Equal(want, got);
    }

    /// <summary>A conversation that outgrows the load's reserve is sized with headroom, so its next turns (a 300-token reply and a 900-token
    /// message each) still fit the caches it has and keep reusing the state, where an exact fit would be outgrown on the next turn.</summary>
    [Fact]
    public void Cpu_AConversationPastTheReserve_KeepsRoomForItsNextTurns()
    {
        using IBackend cpu = new CpuBackend();
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(ModelDir, "config.json"))).NumLayers;
        using Qwen4Model model = Qwen4Model.Load(ModelDir, HartsyInference.LLM.Transformer.LlmPlacement.Single(cpu, layers),
            new Qwen4LoadOptions { ReservedContextTokens = 8192 });
        const int Prompt = 9000, Reply = 300;
        int exact = model.ContextFor(Prompt, Reply);
        int sized = model.ContextFor(Prompt, Math.Max(Reply, Qwen4Model.ReplyAllowance) + Qwen4SsmModel.GrowthHeadroom(Prompt));
        Assert.True(model.ContextFor(Prompt + Reply + 900, Reply) > exact, "the exact fit already holds the next turn; the case is not exercised");
        for (int turn = 1; turn <= 4; turn++)
            Assert.True(model.ContextFor(Prompt + turn * (Reply + 900), Reply) <= sized, $"turn {turn + 1} outgrows the {sized}-token caches");
    }

    /// <summary>The indexer went live during the reply: its waiting rows are gone, so the state cannot go back to the mark and is left as it was.</summary>
    [Fact]
    public void Cpu_AnIndexerThatWentLiveAfterTheMark_RefusesToGoBack()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(ModelDir, cpu, cfg => cfg with { IndexerBudget = 8 });
        model.HostSelection = false;
        using Qwen4DecodeState st = model.NewState();
        model.Advance(st, Ids(6, 0), null);
        using Qwen4Model.StateMark mark = model.Mark(st);
        model.Advance(st, Ids(10, 3), null);
        Assert.False(model.TryRollBack(st, mark));
        Assert.Equal(16, st.Length);
    }
}
