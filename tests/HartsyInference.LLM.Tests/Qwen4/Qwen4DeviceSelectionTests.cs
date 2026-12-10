using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The sparse selection on the layer's backend (device indexer keys, <c>IndexerScores</c>, <c>SparseTopK</c>, the paged
/// attention over the selected groups) against the host route it replaces (the host indexer and an additive mask over the whole cache),
/// on the tiny sparse checkpoint with budgets of one and two groups, so every row past the budget selects. The tolerance, fixed before
/// the first run, is 1e-5 on every hidden value: the two routes keep the same keys and differ only in summation order. The control
/// with a budget past the sequence (no selection) must differ by more than 1e-3, or the comparison would not see a wrong selection.</summary>
public sealed class Qwen4DeviceSelectionTests
{
    private const float Tolerance = 1e-5f;

    private static string ModelDir => Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_sparse", "model");

    private static int[] Ids(int length)
    {
        int[] fixture = Qwen4EngineParityTests.ReadIds(Path.Combine(Qwen4CachedDecodeTests.FixtureRoot, "tiny_sparse"));
        return [.. Enumerable.Range(0, length).Select(i => fixture[(i * 7 + i / fixture.Length) % fixture.Length])];
    }

    private static Qwen4Model Load(IBackend backend, int budget, bool hostSelection)
    {
        Qwen4Model model = Qwen4Model.Load(ModelDir, backend, cfg => cfg with { IndexerBudget = budget });
        model.HostSelection = hostSelection;
        return model;
    }

    /// <summary>Runs <paramref name="ids"/> through one state in <paramref name="chunks"/> and returns every row's hidden state.</summary>
    private static float[] Run(Qwen4Model model, int[] ids, int[] chunks)
    {
        using Qwen4DecodeState st = model.NewState();
        List<float> rows = [];
        int at = 0;
        foreach (int size in chunks)
        {
            rows.AddRange(model.Advance(st, ids[at..(at + size)], null));
            at += size;
        }
        Assert.Equal(ids.Length, at);
        return [.. rows];
    }

    public static TheoryData<int, int[]> Plans => new()
    {
        // budget, chunks of a 64-token sequence
        { 4, [64] },                                        // one prefill pass past the budget
        { 4, [3, 1, 1, 1, 1, 1, 56] },                      // decode steps under the budget, then a long append
        { 8, [40, .. Enumerable.Repeat(1, 24)] },           // a long prefill, then single decode steps
        { 8, [1, 9, 2, 30, 1, 1, 20] },                     // uneven turns: a multi-turn conversation's appends
        { 8, [.. Enumerable.Repeat(1, 64)] },               // every row its own step
    };

    /// <summary>The exact mode (<c>numerics.sdpaNoTf32</c>) builds the model on the reference route, whose attention is the pre-selection route's;
    /// the default builds it on the device route.</summary>
    [Fact]
    public void ExactKnob_SelectsTheReferenceRoute()
    {
        using CpuBackend backend = new();
        KnobStore.Set(EngineKnobs.SdpaNoTf32, false);
        using (Qwen4Model plain = Qwen4Model.Load(ModelDir, backend)) Assert.False(plain.HostSelection);
        KnobStore.Set(EngineKnobs.SdpaNoTf32, true);
        try
        {
            using Qwen4Model exact = Qwen4Model.Load(ModelDir, backend);
            Assert.True(exact.HostSelection);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.SdpaNoTf32);
        }
    }

    [Theory]
    [MemberData(nameof(Plans))]
    public void Cpu_DeviceSelection_MatchesTheHostRoute(int budget, int[] chunks)
    {
        using IBackend cpu = new CpuBackend();
        int[] ids = Ids(chunks.Sum());
        using Qwen4Model device = Load(cpu, budget, hostSelection: false);
        using Qwen4Model host = Load(cpu, budget, hostSelection: true);
        AssertClose(Run(host, ids, chunks), Run(device, ids, chunks), Tolerance, "device against host selection");
    }

    /// <summary>The prefill equals the step decode: the rows of a one-pass prefill past the budget are those of the same tokens fed one at
    /// a time, and of a split into passes.</summary>
    [Fact]
    public void Cpu_DeviceSelection_PrefillEqualsStepDecode()
    {
        using IBackend cpu = new CpuBackend();
        int[] ids = Ids(48);
        using Qwen4Model model = Load(cpu, 8, hostSelection: false);
        float[] prefill = Run(model, ids, [48]);
        AssertClose(prefill, Run(model, ids, [.. Enumerable.Repeat(1, 48)]), Tolerance, "prefill against step decode");
        model.MaxPassRows = 5;
        AssertClose(prefill, Run(model, ids, [48]), Tolerance, "one pass against passes of five rows");
    }

    /// <summary>Regeneration after a long prefill: a fresh state given the same prefix, then another continuation, gives the rows a single
    /// run of that sequence gives; nothing of the first state's selection leaks.</summary>
    [Fact]
    public void Cpu_DeviceSelection_RegenerationAfterALongPrefill_MatchesASingleRun()
    {
        using IBackend cpu = new CpuBackend();
        int[] ids = Ids(56);
        using Qwen4Model model = Load(cpu, 8, hostSelection: false);
        using (Qwen4DecodeState first = model.NewState())
        {
            model.Advance(first, ids[..40], null);
            for (int t = 40; t < 50; t++) model.Advance(first, [ids[(t * 3) % ids.Length]], null);
        }
        int[] continuation = [.. ids[..40], .. ids[40..]];
        AssertClose(Run(model, continuation, [56]), Run(model, continuation, [40, .. Enumerable.Repeat(1, 16)]), Tolerance, "regenerated continuation");
    }

    /// <summary>The negative control: with a budget past the sequence nothing is selected away, and the rows past the small budget differ.</summary>
    [Fact]
    public void Cpu_NoSelectionControl_Differs()
    {
        using IBackend cpu = new CpuBackend();
        int[] ids = Ids(64);
        using Qwen4Model selected = Load(cpu, 8, hostSelection: false);
        using Qwen4Model dense = Load(cpu, 1024, hostSelection: false);
        float[] a = Run(selected, ids, [64]), b = Run(dense, ids, [64]);
        int d = selected.Config.HiddenSize;
        float worst = 0;
        for (int i = 12 * d; i < a.Length; i++) worst = MathF.Max(worst, MathF.Abs(a[i] - b[i]));
        Assert.True(worst > 1e-3f, $"the selection changed nothing: max difference {worst}");
    }

    /// <summary>A sequence longer than the load's reserve gets caches sized once for its prompt and reply (at least 2,048 reply tokens, to a
    /// multiple of 1,024): they never grow while it runs past the budget, and a sequence that fits the reserve keeps it.</summary>
    [Fact]
    public void Cpu_ASequencePastTheReserve_IsAllocatedOnceAtItsOwnSize()
    {
        using IBackend cpu = new CpuBackend();
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(ModelDir, "config.json"))).NumLayers;
        using Qwen4Model small = Qwen4Model.Load(ModelDir, LlmPlacement.Single(cpu, layers), new Qwen4LoadOptions { ReservedContextTokens = 64 });
        int tokens = small.PlanSequenceContext(100, 0);
        Assert.Equal(3072, tokens);
        using Qwen4Model large = Qwen4Model.Load(ModelDir, LlmPlacement.Single(cpu, layers), new Qwen4LoadOptions { ReservedContextTokens = 8192 });
        Assert.Equal(8192, large.PlanSequenceContext(100, 0));

        int[] ids = Ids(140);
        using Qwen4DecodeState st = small.NewState(tokens);
        small.Advance(st, ids[..100], null);
        int[] generations = [.. st.Layers.Select(l => l.Attention?.Generation ?? -1)];
        for (int t = 100; t < ids.Length; t++) small.Advance(st, ids[t..(t + 1)], null);
        Assert.Equal(generations, st.Layers.Select(l => l.Attention?.Generation ?? -1));
        Assert.All(st.Layers, l => Assert.True(l.Attention is null || l.Attention.Keys.Shape[2] == tokens, "the cache is not the planned size"));
    }

    /// <summary>A reserve the user set (<c>vram.textContextTokens</c>) holds a prompt that fills it to the last few tokens: no reply allowance is
    /// added on top, so a request within it is never re-planned. The planned reserve keeps its allowance; a prompt past either is planned at
    /// its own size.</summary>
    [Fact]
    public void Cpu_AUserSetReserve_HoldsEveryRequestWithinIt()
    {
        using IBackend cpu = new CpuBackend();
        int layers = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(ModelDir, "config.json"))).NumLayers;
        using Qwen4Model user = Qwen4Model.Load(ModelDir, LlmPlacement.Single(cpu, layers),
            new Qwen4LoadOptions { ReservedContextTokens = 32768, ContextSetByUser = true });
        using Qwen4Model planned = Qwen4Model.Load(ModelDir, LlmPlacement.Single(cpu, layers), new Qwen4LoadOptions { ReservedContextTokens = 32768 });
        Assert.Equal(32768, user.PlanSequenceContext(31000, 0));
        Assert.Equal(32768, user.PlanSequenceContext(31000, 1700));
        Assert.Equal(32768, user.PlanSequenceContext(32760, 0));
        // Past the reserve: the prompt, a 2,048-token reply allowance and 8, to a multiple of 1,024.
        Assert.Equal(33792, planned.PlanSequenceContext(31000, 0));
        Assert.Equal(35840, user.PlanSequenceContext(32761, 0));
        Assert.Contains("set by vram.textContextTokens", user.DescribeContextReserve());
        Assert.Contains("planned from the loading request", planned.DescribeContextReserve());
    }

    private static void AssertClose(float[] want, float[] got, float tolerance, string what)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            Assert.True(float.IsFinite(got[i]), $"{what}: value {i} is {got[i]}");
            worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
        }
        Assert.True(worst <= tolerance, $"{what}: max difference {worst} exceeds {tolerance}");
    }
}
