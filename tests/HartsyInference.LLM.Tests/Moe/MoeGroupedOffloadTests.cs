using HartsyInference.Core.Backends.Cpu.Moe;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The large-batch routed stage under an attached expert offload (<c>MoeFeedForward.ForwardGroupedOffload</c>): every expert in one
/// grouped call, the cached ones from the cache's copies and the misses from copies uploaded for the call. At the Qwen4-35B-A3B layer widths
/// (32 experts, 8 per token, 80-token passes) with the ggml-org and owner mixes: passes that hit only cached experts, only misses, and both,
/// must equal the resident grouped path bit for bit (same kernels, tiles and bytes), and leave the offload and cache stats of the host-routed
/// offload loop, whose output they must match within the grouped block's tolerance.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MoeKnobCollection.Name)]
public sealed class MoeGroupedOffloadTests(ITestOutputHelper output)
{
    private const int Hidden = 2048, Experts = 32, TopK = 8, Inter = 512, SharedInter = 512, Cached = 16, Tokens = 80;

    // Fixed before the run. Against the resident grouped path: bit-identical. Against the host-routed loop (host router, per-expert GEMMs
    // over BF16 weight casts, CPU experts for small misses): the grouped block's bound, 1e-2 of the output scale (MoeGroupedMmaParityTests).
    private const double LoopTolerance = 1e-2;

    public static TheoryData<string, int, int, string, string> Cases => new()
    {
        // name, first routed expert, routed experts (the cache holds experts 0..15), gate/up type, down type
        { "cached only", 0, 16, "Q4_K", "Q5_K" },
        { "misses only", 16, 16, "Q4_K", "Q5_K" },
        { "mixed", 4, 24, "Q4_K", "Q5_K" },
        { "mixed, ggml-org types", 8, 16, "Q4_K", "Q6_K" },
        { "mixed, Q8_0", 8, 16, "Q8_0", "Q8_0" },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void OnePass_EqualsTheResidentPath_AndKeepsTheLoopsStats(string name, int first, int count, string gateUp, string down)
    {
        if (DeviceProbe.CudaSkipReason(1) is { } skip) { output.WriteLine(skip); return; }
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, TopK, Inter, SharedInter, Type(gateUp), Type(down), DType.Q8_0,
            patterns: Experts, seed: 31);
        using Tensor x = Qwen4MoeLayerFixture.Input(Tokens, Hidden, 7);
        SteerRouter(layer, x, first, count);

        float[] resident = Resident(layer, x);
        foreach (bool hostRunner in new[] { true, false })
        {
            Result grouped = Run([layer], [x], grouped: true, hostRunner, admit: true)[0];
            Result loop = Run([layer], [x], grouped: false, hostRunner, admit: true)[0];
            string label = $"{name}, {(hostRunner ? "host runner" : "device only")}";
            Assert.Equal(1, grouped.GroupedCalls);
            Assert.Equal(0, loop.GroupedCalls);
            int cachedFirst = Math.Max(first, 0), cachedEnd = Math.Min(first + count, Cached);
            if (cachedEnd <= cachedFirst) Assert.Equal(0, grouped.Stats.ResidentRows);
            if (first >= 0 && first + count <= Cached) Assert.Equal(0, grouped.Stats.StreamedRows + grouped.Stats.HostRows);
            Assert.Equal(0, grouped.Stats.HostRows);
            Assert.Equal((long)Tokens * TopK, grouped.Stats.ResidentRows + grouped.Stats.StreamedRows);
            AssertSameStats(label, loop, grouped);
            Assert.Equal(resident, grouped.Output);
            AssertClose(label, loop.Output, grouped.Output);
            output.WriteLine($"{label}: {grouped.Stats}, streamed experts {grouped.StreamedExperts}");
        }
    }

    /// <summary>Six prefill passes of differently steered routing through two layers sharing one cache, with eager admission (every miss may
    /// displace a resident expert), so the cache admits and evicts between passes: the grouped path must leave the loop's cache and offload
    /// stats behind pass by pass, and a second run must repeat the first bit for bit.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Sequence_AdmissionAndEviction_MatchTheLoop_AndRepeat(bool hostRunner)
    {
        if (DeviceProbe.CudaSkipReason(1) is { } skip) { output.WriteLine(skip); return; }
        using Qwen4MoeLayerFixture firstLayer = new(Hidden, Experts, TopK, Inter, SharedInter, DType.Q4_K, DType.Q5_K, DType.Q8_0,
            patterns: Experts, seed: 9);
        using Qwen4MoeLayerFixture secondLayer = new(Hidden, Experts, TopK, Inter, SharedInter, DType.Q5_K, DType.Q6_K, DType.Q8_0,
            patterns: Experts, seed: 10);
        Qwen4MoeLayerFixture[] layers = [firstLayer, secondLayer];
        // Both layers share one router steering per input: the inputs carry the steering column, each layer's router reads it the same way.
        int[] firsts = [0, 16, 8, 20, 0, 12];
        Tensor[] inputs = [.. firsts.Select((f, i) => Qwen4MoeLayerFixture.Input(24 + 16 * (i % 3), Hidden, 60 + i))];
        try
        {
            for (int i = 0; i < inputs.Length; i++) MarkSteering(inputs[i], i);
            foreach (Qwen4MoeLayerFixture l in layers) SteerRouterBySlot(l, firsts, 16);
            List<Result> loop = Run(layers, inputs, grouped: false, hostRunner, admit: false);
            List<Result> grouped = Run(layers, inputs, grouped: true, hostRunner, admit: false);
            List<Result> again = Run(layers, inputs, grouped: true, hostRunner, admit: false);
            Assert.True(grouped[^1].Cache.Evictions > 0, "The sequence must evict.");
            Assert.True(grouped[^1].Stats.StreamedRows > 0 && grouped[^1].Stats.ResidentRows > 0, "The sequence must run cached experts and misses.");
            Assert.Equal(2 * inputs.Length, grouped[^1].GroupedCalls);
            for (int s = 0; s < grouped.Count; s++)
            {
                AssertSameStats($"step {s}", loop[s], grouped[s]);
                AssertClose($"step {s}", loop[s].Output, grouped[s].Output);
                Assert.Equal(grouped[s].Output, again[s].Output);
                Assert.Equal(grouped[s].Cache, again[s].Cache);
            }
            output.WriteLine($"after {inputs.Length} passes: {grouped[^1].Stats}, {grouped[^1].Cache}, "
                + $"streamed experts {grouped[^1].StreamedExperts}");
        }
        finally
        {
            foreach (Tensor t in inputs) t.Dispose();
        }
    }

    private sealed record Result(float[] Output, MoeOffloadStats Stats, ExpertCacheStats Cache, long GroupedCalls, long StreamedExperts);

    /// <summary>The block with every expert resident as one stack (the trunk's all-resident placement), on the grouped path.</summary>
    private static float[] Resident(Qwen4MoeLayerFixture layer, Tensor x)
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        MoeFeedForward block = layer.Load(cuda);
        Assert.True(block.CanRunGrouped(cuda), "The resident block must take the grouped path.");
        using Tensor y = block.Forward(cuda, x, (int)x.Shape[1]);
        return y.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Runs each input in order through one fresh block per layer, all sharing a fresh offload (a cache of <see cref="Cached"/> experts
    /// seeded evenly across the layers, experts 0.. of each) on their own backend, on the grouped offload path or the loop; after each block
    /// call, the output, offload and cache stats, and the grouped calls and streamed experts so far.</summary>
    /// <param name="hostRunner">The packed CPU runner (small misses run on the CPU in the loop), or none (every miss uploads, admissions
    /// before the run).</param>
    /// <param name="admit">The default admission (hot misses need a decayed score of 8 to displace); false admits every miss's swap.</param>
    private static List<Result> Run(Qwen4MoeLayerFixture[] layers, Tensor[] inputs, bool grouped, bool hostRunner, bool admit)
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        MoeFeedForward[] blocks = new MoeFeedForward[layers.Length];
        for (int l = 0; l < layers.Length; l++)
        {
            blocks[l] = new(layers[l].Config, Hidden, lowVram: false);
            blocks[l].LoadWeights(layers[l].Weights, Qwen4MoeLayerFixture.Prefix);
            cuda.PreloadWeights(blocks[l].EnumerateDenseWeights());
        }
        List<Tensor> experts = [.. blocks.SelectMany(static b => b.EnumerateExpertWeights())];
        long expertBytes = Tensor.ComputeByteSize(experts[0].Shape, experts[0].DType) + Tensor.ComputeByteSize(experts[1].Shape, experts[1].DType)
            + Tensor.ComputeByteSize(experts[2].Shape, experts[2].DType);
        CudaExpertCache cache = new(cuda, Cached * expertBytes);
        if (cuda.StreamingCache is CudaStreamingWeightCache streaming) streaming.ExcludeFromAutoPromotion(experts);
        MoeExpertOffload? offload = null;
        PackedExpertHostRunner? runner = hostRunner ? new(Hidden, Inter, key => offload!.Resolve(key)) : null;
        offload = new MoeExpertOffload(cache, runner,
            new DecayedLfuHysteresisPolicy(CudaMoeOffload.ScoreDecayPerAccess, CudaMoeOffload.VictimHysteresis))
        {
            AdmitMinScore = admit ? 8.0 : 0.0,
        };
        List<Result> steps = [];
        try
        {
            for (int l = 0; l < blocks.Length; l++) blocks[l].AttachOffload(offload, l);
            offload.Seed([.. Enumerable.Range(0, blocks.Length).Select(static l => (l, Experts))], Cached / blocks.Length);
            KnobStore.Set(EngineKnobs.MoeGroupedOffload, grouped);
            foreach (Tensor x in inputs)
            {
                int tokens = (int)x.Shape[1];
                foreach (MoeFeedForward block in blocks)
                {
                    using Tensor y = block.Forward(cuda, x, tokens);
                    float[] values = y.AsReadOnlySpan<float>().ToArray();
                    steps.Add(new(values, offload.Stats, offload.CacheBase.Stats, blocks.Sum(static b => b.GroupedOffloadCalls),
                        blocks.Sum(static b => b.GroupedOffloadStreamedExperts)));
                }
            }
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.MoeGroupedOffload);
            offload.Dispose();
        }
        return steps;
    }

    /// <summary>The loop's stats: the same cached rows, admissions and cache; its CPU and streamed rows are all streamed on the grouped
    /// path.</summary>
    private static void AssertSameStats(string label, Result loop, Result grouped)
    {
        Assert.True(loop.Stats.ResidentRows == grouped.Stats.ResidentRows,
            $"{label}: resident rows {grouped.Stats.ResidentRows}, loop {loop.Stats.ResidentRows}");
        Assert.Equal(loop.Stats.Admitted, grouped.Stats.Admitted);
        Assert.Equal(loop.Stats.HostRows + loop.Stats.StreamedRows, grouped.Stats.StreamedRows);
        Assert.Equal(0, grouped.Stats.HostRows);
        Assert.Equal(loop.Cache, grouped.Cache);
    }

    private void AssertClose(string name, float[] want, float[] got)
    {
        double scale = 0, worst = 0;
        foreach (float v in want) scale = Math.Max(scale, Math.Abs(v));
        for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(want[i] - got[i]));
        output.WriteLine($"{name}: max |grouped - loop| = {worst:E3}, max |loop| = {scale:E3}, relative {worst / scale:E3}");
        Assert.True(scale > 0, "The loop output is all zeros.");
        Assert.True(worst <= LoopTolerance * scale,
            $"{name}: grouped differs from the loop by {worst / scale:E3} of the output scale (bound {LoopTolerance:E1}).");
    }

    // Steering: input column 0 is set to 1 and the router reads it with +5 for the experts a pass may take and -5 for the rest, a logit gap of
    // 10 against the random part's spread of about 1, so every token picks its 8 experts among the steered ones.
    private const float Steer = 5f;

    /// <summary>Steers every token of <paramref name="x"/> to experts <paramref name="first"/> .. + <paramref name="count"/> - 1 (mod E).</summary>
    private static void SteerRouter(Qwen4MoeLayerFixture layer, Tensor x, int first, int count)
    {
        Span<float> xs = x.AsSpan<float>();
        for (int t = 0; t < (int)x.Shape[1]; t++) xs[t * Hidden] = 1f;
        Span<float> w = layer.Weights[Qwen4MoeLayerFixture.Prefix + ".mlp.gate.weight"].AsSpan<float>();
        for (int e = 0; e < Experts; e++) w[e * Hidden] = InRange(e, first, count) ? Steer : -Steer;
    }

    /// <summary>Input <paramref name="slot"/> of a sequence carries 1 in column 1 + slot (and 0 in the other steering columns).</summary>
    private static void MarkSteering(Tensor x, int slot)
    {
        Span<float> xs = x.AsSpan<float>();
        for (int t = 0; t < (int)x.Shape[1]; t++)
            for (int c = 1; c <= 8; c++) xs[t * Hidden + c] = c == 1 + slot ? 1f : 0f;
    }

    /// <summary>Column 1 + slot steers to experts <c>firsts[slot]</c> .. + <paramref name="count"/> - 1 (mod E).</summary>
    private static void SteerRouterBySlot(Qwen4MoeLayerFixture layer, int[] firsts, int count)
    {
        Span<float> w = layer.Weights[Qwen4MoeLayerFixture.Prefix + ".mlp.gate.weight"].AsSpan<float>();
        for (int e = 0; e < Experts; e++)
            for (int s = 0; s < firsts.Length; s++) w[e * Hidden + 1 + s] = InRange(e, firsts[s], count) ? Steer : -Steer;
    }

    private static bool InRange(int e, int first, int count) => (e - first + Experts) % Experts < count;

    private static DType Type(string name) => name switch
    {
        "Q4_K" => DType.Q4_K,
        "Q5_K" => DType.Q5_K,
        "Q6_K" => DType.Q6_K,
        "Q8_0" => DType.Q8_0,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such case type."),
    };
}
