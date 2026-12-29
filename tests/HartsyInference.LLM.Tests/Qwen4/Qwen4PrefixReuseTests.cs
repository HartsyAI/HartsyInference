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

    /// <summary>A turn past the load's reserve is sized with headroom through <see cref="Qwen4SsmModel.ReusePrefix"/>, so the next turn, which
    /// outgrows an exact fit of the first, still fits the caches the state has and keeps it: only its new tokens are prefilled.</summary>
    [Fact]
    public void Cpu_ATurnPastTheReserve_IsSizedWithHeadroom_SoTheNextTurnKeepsTheState()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel model = LoadPleGguf(cpu, reserve: 512);
        const int ReplyLimit = 8;
        Random random = new(3);
        int[] turn1 = RandomIds(random, 1000, model.VocabSize);
        Assert.True(model.Trunk.ContextFor(turn1.Length, ReplyLimit) > model.Trunk.ReservedContextTokens,
            "turn 1 fits the reserve; the case is not exercised");
        Assert.Equal(0, model.ReusePrefix(turn1, ReplyLimit, "conversation"));
        List<int> held = [.. turn1, .. Generate(model, cpu, model.ForwardLastLogits(cpu, turn1), ReplyLimit)];
        int[] turn2 = [.. held, .. RandomIds(random, 30, model.VocabSize)];
        Assert.True(model.Trunk.ContextFor(turn2.Length, ReplyLimit) > model.Trunk.ContextFor(turn1.Length, ReplyLimit),
            "an exact fit of turn 1 already holds turn 2; the case is not exercised");
        Assert.Equal(held.Count, model.ReusePrefix(turn2, ReplyLimit, "conversation"));
        Assert.Equal(model.VocabSize, model.ForwardLastLogits(cpu, turn2[held.Count..]).Length);
    }

    [Fact]
    public void CappedRequest_ReleasesPreviouslyExpandedState_ButKeepsAnAdmittedPrefix()
    {
        using IBackend cpu = new CpuBackend();
        // Physical cache pages round this odd reserve up. Ordinary padding is not growth.
        using Qwen4SsmModel model = LoadPleGguf(cpu, reserve: 511);
        Random random = new(3);
        int[] prompt = RandomIds(random, 32, model.VocabSize);
        Assert.Equal(0, model.ReusePrefix(prompt, 8, "conversation"));
        model.ForwardLastLogits(cpu, prompt);
        model.ReleaseExpandedContext();
        int[] turn = [.. prompt, .. RandomIds(random, 8, model.VocabSize)];
        Assert.Equal(prompt.Length, model.ReusePrefix(turn, 8, "conversation"));
        int[] large = [.. prompt, .. RandomIds(random, 600, model.VocabSize)];
        Assert.Equal(prompt.Length, model.ReusePrefix(large, 8, "conversation"));
        // A capped preview predicts the release without actually discarding the longer conversation.
        Assert.Equal(0, model.ContextStorageBytes(0, model.Trunk.Config.NumLayers, turn, "conversation", static _ => true).AllocatedBytes);
        Assert.Equal(prompt.Length, model.ReusePrefix(turn, 8, "conversation"));
        model.ReleaseExpandedContext();
        Assert.Equal(0, model.ReusePrefix(turn, 8, "conversation"));
    }

    [Fact]
    public void ContextStorage_OnlyCreditsRetainedDeviceBuffersInTheAdmittedScope()
    {
        using IBackend cpu = new CpuBackend();
        const int reserve = 511;
        using Qwen4SsmModel model = LoadPleGguf(cpu, reserve);
        Qwen4Config cfg = model.Trunk.Config;
        int layers = cfg.NumLayers;
        int linear = Enumerable.Range(0, layers).Count(cfg.IsLinear);
        Assert.Equal(layers - 1, linear);
        Assert.False(cfg.IsLinear(layers - 1));
        long oneState = linear * cfg.DeltaNetStateBytes();
        long pending = Qwen4Config.PendingReserveBytes(reserve, cfg.HiddenSize, cfg.IndexerBudget, cfg.IndexerCompressRatio);
        long kv = Qwen4Config.AttentionCacheRows(reserve, cfg.IndexerCompressRatio)
            * Qwen4Config.AttentionCacheBytesPerToken(cfg.NumKvHeads, cfg.HeadDim);
        long keys = Qwen4Config.IndexerReserveBytes(512, cfg.IndexerHeadDim, cfg.IndexerCompressRatio);
        long required = kv + pending + keys + (Qwen4SsmModel.MaxMarks + 2) * oneState;
        Random random = new(4);
        int[] first = RandomIds(random, 32, model.VocabSize), second = [.. first, .. RandomIds(random, 32, model.VocabSize)];
        int[] third = [.. second, 6];
        const string scope = "first";
        Assert.Equal((required, 0L), model.ContextStorageBytes(0, layers, first, scope, static _ => true));
        Assert.Equal(0, model.ReusePrefix(first, 8, scope));
        model.ForwardLastLogits(cpu, first);

        // CPU buffers have no CUDA binding. A split charges each parameter once, including the output mixer.
        long parameters = model.Trunk.PendingParameterBytes(0, layers);
        Assert.True(parameters > 0);
        Assert.Equal(parameters, model.Trunk.PendingParameterBytes(0, linear) + model.Trunk.PendingParameterBytes(linear, layers));
        // The injected probe below simulates fully resident stages.
        Assert.Equal((required, 0L), model.ContextStorageBytes(0, layers, second, scope));
        Assert.Equal((required, 0L), model.ContextStorageBytes(0, layers, second, null, static _ => true));
        Assert.Equal((required, 0L), model.ContextStorageBytes(0, layers, second, "other", static _ => true));
        int[] miss = [.. second];
        miss[0]++;
        Assert.Equal((required, 0L), model.ContextStorageBytes(0, layers, miss, scope, static _ => true));
        // A miss may release the previous conversation before measuring free memory again. These are
        // disposable bytes, never permission to use a different conversation's cached tokens.
        long disposable = kv + pending + 2 * oneState;
        Assert.Equal(0, model.DiscardableContextBytes(miss, scope));
        Assert.Equal(disposable, model.DiscardableContextBytes(miss, scope, static _ => true));
        Assert.Equal(disposable, model.DiscardableContextBytes(second, "other", static _ => true));
        Assert.Equal(disposable, model.DiscardableContextBytes(second, null, static _ => true));
        Assert.Equal(0, model.DiscardableContextBytes(second, scope, static _ => true));
        Assert.Equal(0, model.DiscardableContextBytes(first, scope, static _ => true));
        Assert.Equal((required, kv + pending + 2 * oneState), model.ContextStorageBytes(0, layers, second, scope, static _ => true));
        Assert.Equal((kv + pending + keys, kv + pending), model.ContextStorageBytes(linear, layers, second, scope, static _ => true));
        Assert.Equal(((Qwen4SsmModel.MaxMarks + 2) * oneState, 2 * oneState),
            model.ContextStorageBytes(0, linear, second, scope, static _ => true));
        Assert.Equal(first.Length, model.ReusePrefix(second, 8, scope));
        model.ForwardLastLogits(cpu, second[first.Length..]);
        Assert.Equal(2, model.MarkCount);
        // Returning to the first prompt prunes the second mark. Neither preview should change the held state.
        Assert.Equal((required, kv + pending + 2 * oneState), model.ContextStorageBytes(0, layers, first, scope, static _ => true));
        Assert.Equal((required, kv + pending + 3 * oneState), model.ContextStorageBytes(0, layers, third, scope, static _ => true));
        Assert.Equal(2, model.MarkCount);
        Assert.Equal(first.Length - Qwen4SsmModel.MarkLead, model.ReusePrefix(first, 8, scope));
        Assert.Equal(1, model.MarkCount);
        model.ResetState();
        Assert.Equal((required, 0L), model.ContextStorageBytes(0, layers, first, scope, static _ => true));
    }

    [Fact]
    public void ContextStorage_AfterIndexerActivation_CreditsItsKeysInsteadOfReleasedPendingRows()
    {
        using IBackend cpu = new CpuBackend();
        const int reserve = 511;
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(ModelDir, "config.json"))).NumLayers;
        using Qwen4SsmModel model = Qwen4SsmModel.ForTrunkForTest(Qwen4Model.Load(ModelDir,
            HartsyInference.LLM.Transformer.LlmPlacement.Single(cpu, layers), new Qwen4LoadOptions { ReservedContextTokens = reserve },
            cfg => cfg with { IndexerBudget = 4 }));
        model.Trunk.HostSelection = false;
        Qwen4Config cfg = model.Trunk.Config;
        int layer = Enumerable.Range(0, layers).First(i => !cfg.IsLinear(i));
        int[] prompt = Ids(32, 0), follow = [.. prompt, 6];
        Assert.Equal(0, model.ReusePrefix(prompt, 8, "scope"));
        model.ForwardLastLogits(cpu, prompt);
        (long required, long allocated) = model.ContextStorageBytes(layer, layer + 1, follow, "scope", static _ => true);
        long pending = Qwen4Config.PendingReserveBytes(reserve, cfg.HiddenSize, cfg.IndexerBudget, cfg.IndexerCompressRatio);
        Assert.True(allocated > 0);
        Assert.Equal(pending, required - allocated);
        // A residency probe that cannot establish device ownership of the two-dimensional indexer keys credits only K/V.
        long kv = Qwen4Config.AttentionCacheRows(reserve, cfg.IndexerCompressRatio)
            * Qwen4Config.AttentionCacheBytesPerToken(cfg.NumKvHeads, cfg.HeadDim);
        Assert.Equal(kv, model.ContextStorageBytes(layer, layer + 1, follow, "scope", static tensor => tensor.Shape.Rank == 4).AllocatedBytes);
    }

    /// <summary>A turn that adds fewer than <see cref="Qwen4SsmModel.MarkLead"/> tokens still takes a mark, at its first new token, so
    /// regenerating its reply goes back there (rather than to an older mark) and gives the first run's logits.</summary>
    [Fact]
    public void Cpu_AShortTurn_TakesAMarkAtItsFirstNewToken()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel model = LoadPleGguf(cpu, reserve: 0);
        Random random = new(4);
        int[] turn1 = RandomIds(random, 40, model.VocabSize);
        model.ReusePrefix(turn1, 8, "conversation");
        List<int> held = [.. turn1, .. Generate(model, cpu, model.ForwardLastLogits(cpu, turn1), 4)];
        int[] turn2 = [.. held, .. RandomIds(random, 5, model.VocabSize)];
        Assert.Equal(held.Count, model.ReusePrefix(turn2, 8, "conversation"));
        float[] first = model.ForwardLastLogits(cpu, turn2[held.Count..]);
        Assert.Equal(held.Count + 1, model.MarkLengths[^1]);
        Generate(model, cpu, first, 3);

        Assert.Equal(held.Count + 1, model.ReusePrefix(turn2, 8, "conversation"));
        Assert.Equal(first, model.ForwardLastLogits(cpu, turn2[(held.Count + 1)..]));
    }

    /// <summary>A mark that cannot be taken is dropped and the request goes on, with the logits of the same passes when the mark is taken.</summary>
    [Fact]
    public void Cpu_AMarkThatFails_IsDropped_AndTheRequestGoesOn()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel marked = LoadPleGguf(cpu, reserve: 0);
        using Qwen4SsmModel failing = LoadPleGguf(cpu, reserve: 0);
        int[] prompt = RandomIds(new Random(9), 40, marked.VocabSize);
        marked.ReusePrefix(prompt, 8, "conversation");
        failing.ReusePrefix(prompt, 8, "conversation");
        failing.FailNextMarkForTest = true;
        float[] want = marked.ForwardLastLogits(cpu, prompt);
        Assert.Equal(want, failing.ForwardLastLogits(cpu, prompt));
        Assert.Equal(1, marked.MarkCount);
        Assert.Equal(0, failing.MarkCount);
        Assert.Equal(1, failing.DroppedMarks);
    }

    /// <summary>A forward refused before it runs keeps the conversation: a token outside the vocabulary at the end of a turn whose mark splits
    /// it in two passes, then the same turn past the context, change nothing. The next turn reuses the whole state and gives the logits and
    /// marks of a model that never saw the refused calls.</summary>
    [Fact]
    public void Cpu_ARefusedForward_KeepsTheConversation()
    {
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel refused = LoadPleGguf(cpu, reserve: 0);
        using Qwen4SsmModel control = LoadPleGguf(cpu, reserve: 0);
        Random random = new(6);
        int[] turn1 = RandomIds(random, 40, refused.VocabSize), added = RandomIds(random, 30, refused.VocabSize);
        int[] turn2 = [.. turn1, .. added];
        void FirstTurn(Qwen4SsmModel model)
        {
            model.ReusePrefix(turn1, 8, "conversation");
            model.ForwardLastLogits(cpu, turn1);
            Assert.Equal(turn1.Length, model.ReusePrefix(turn2, 8, "conversation"));
        }
        FirstTurn(refused);
        FirstTurn(control);

        Assert.Throws<ArgumentOutOfRangeException>(() => refused.ForwardLastLogits(cpu, [.. added[..^1], refused.VocabSize]));
        int limit = refused.Trunk.ContextLimit;
        refused.Trunk.ContextLimit = turn2.Length - 1;
        Assert.Throws<InvalidOperationException>(() => refused.ForwardLastLogits(cpu, added));
        refused.Trunk.ContextLimit = limit;
        Assert.Equal(turn1.Length, refused.ReusePrefix(turn2, 8, "conversation"));

        Assert.Equal(control.ForwardLastLogits(cpu, added), refused.ForwardLastLogits(cpu, added));
        Assert.Equal(2, control.MarkCount);
        Assert.Equal(control.MarkLengths, refused.MarkLengths);
    }

    private static Qwen4SsmModel LoadPleGguf(IBackend backend, int reserve)
    {
        int vocab = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_ple", "model",
            "config.json"))).VocabSize;
        return Qwen4SsmModel.Load(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_gguf", "tiny_ple_qwen4exp_f32.gguf"), backend,
            new Qwen4LoadOptions { ReservedContextTokens = reserve }, vocab);
    }

    private static int[] RandomIds(Random random, int count, int vocab) => [.. Enumerable.Range(0, count).Select(_ => random.Next(3, vocab))];

    /// <summary>Feeds <paramref name="count"/> greedy tokens from <paramref name="logits"/> on, as a reply decodes; returns them.</summary>
    private static List<int> Generate(Qwen4SsmModel model, IBackend backend, float[] logits, int count)
    {
        List<int> fed = [];
        for (int i = 0; i < count; i++)
        {
            int next = 0;
            for (int v = 1; v < logits.Length; v++)
                if (logits[v] > logits[next]) next = v;
            fed.Add(next);
            logits = model.ForwardLastLogits(backend, [next]);
        }
        return fed;
    }

    /// <summary>The indexer went live during the reply: its waiting rows are gone, so the state cannot go back to the mark and is left as
    /// it was.</summary>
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
