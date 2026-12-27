using System.Collections.Concurrent;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.Engine.Tests.Qwen4;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The qwen4exp (Qwen4-35B-A3B) GGUF on the Text path: the layer split the engine plans from the header and each device's budget, the refusals
/// by name, the PLE width in the memory estimate, and a chat reply through <see cref="TextService"/> on the CPU.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class Qwen4TextPathTests : IDisposable
{
    private const long Gib = 1L << 30;
    private const long Mib = 1L << 20;

    /// <summary>Vocabulary of the test GGUF. The chat encoder's control tokens sit at 248,044 to 248,069, so the table must reach past them; the real
    /// checkpoint has 248,320 entries.</summary>
    private const int Vocab = 248_070;

    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-qwen4-text-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(128)]
    [InlineData(2048)]
    public void FixedExpertCache_UsesTheConfiguredBudgetOnEveryAutoPrimary(int cacheMb)
    {
        MemoryPolicy policy = new();
        TextPlacementDemand demand = TextPlacementProbe.ForQwen4Cache(new(2 * Gib, 8 * Gib, 8, 0, 16),
            TextPlacementMode.Auto, policy, cacheMb);
        long cache = cacheMb * Mib;
        long required = demand.DenseBytes + TextPlacementPlanner.ReserveBytes + cache;
        TextPlacement Plan(long free) => TextPlacementProbe.PlanSnapshot(demand, null,
            [new("cuda:0", free), new("cuda:1", 24 * Gib)], TextPlacementMode.Auto, policy, 32 * Gib, null, 16);

        TextPlacement rejected = Plan(required - 1);
        Assert.False(rejected.Feasible);
        Assert.Equal(required, rejected.RequiredBytes);
        Assert.Contains("fixed", rejected.Reason);
        foreach (long available in new[] { required, 24 * Gib })
        {
            TextPlacement plan = Plan(available);
            Assert.True(plan.Feasible, plan.Reason);
            Assert.Equal(TextPlacementMode.Offload, plan.Mode);
            Assert.Equal("cuda:0", plan.DeviceKey);
            Assert.Equal(required, Assert.Single(plan.DeviceBudgets!).RequiredBytes);
            Assert.Equal(cache, plan.ExpertBudgetBytes);
            Assert.Equal(Math.Max(1, cache), TextService.Qwen4ExpertCacheBudget(plan.ExpertBudgetBytes, cacheMb));
        }
    }

    [Fact]
    public void FixedExpertCache_RespectsExplicitRoutesAndHostKernels()
    {
        TextPlacementDemand demand = new(2 * Gib, 8 * Gib, 8, 0, 16);
        MemoryPolicy policy = new();
        Assert.Throws<ArgumentException>(() => TextPlacementProbe.ForQwen4Cache(demand, TextPlacementMode.Gpu, policy, 0));
        Assert.Throws<ArgumentException>(() => TextPlacementProbe.ForQwen4Cache(demand, TextPlacementMode.Auto,
            new() { ExpertCacheVram = "1GiB" }, 1025));
        Assert.Null(TextPlacementProbe.ForQwen4Cache(demand, TextPlacementMode.Split, policy, 0).FixedExpertCache);
        TextPlacementDemand fixedCache = TextPlacementProbe.ForQwen4Cache(demand with
        {
            ExpertsHostRunnable = false, ExpertsHostReason = "no matching CPU kernel",
        }, TextPlacementMode.Auto, policy, 0);
        TextPlacement plan = TextPlacementPlanner.Plan(fixedCache, [new("cuda:0", 24 * Gib)], 32 * Gib, TextPlacementMode.Auto);
        Assert.False(plan.Feasible);
        Assert.Contains("no matching CPU kernel", plan.Reason);
    }

    [Fact]
    public void Split_TwoDevices_TilesTheLayersInPipelineOrderByBudget()
    {
        long[] perLayer = [.. Enumerable.Repeat(300 * Mib, 40)];

        IReadOnlyList<LlmStagePlan> plan = TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [24 * Gib, 12 * Gib], perLayer, headBytes: Gib);

        Assert.Equal(2, plan.Count);
        Assert.Equal("cuda:0", plan[0].Device);
        Assert.Equal("cuda:1", plan[1].Device);
        Assert.Equal(0, plan[0].StartLayer);
        Assert.Equal(plan[0].EndLayer, plan[1].StartLayer);
        Assert.Equal(40, plan[1].EndLayer);
        Assert.True(plan[0].EndLayer - plan[0].StartLayer > plan[1].EndLayer - plan[1].StartLayer, "the bigger budget takes more layers");
    }

    [Fact]
    public void Split_AStageThatDoesNotFitItsBudget_IsRefusedNamingTheStageAndLmHead()
    {
        // 40 layers of 300 MB split evenly: 6000 MB each, and the last stage also holds the 1 GB lm_head, so cuda:1 needs 7024 MB against 6 GB.
        long[] perLayer = [.. Enumerable.Repeat(300 * Mib, 40)];

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [6 * Gib, 6 * Gib], perLayer, headBytes: Gib));

        Assert.Contains("cuda:1", ex.Message);
        Assert.Contains("and lm_head", ex.Message);
    }

    [Fact]
    public void Split_ADeviceThatReportsNoFreeMemory_IsRefused()
    {
        long[] perLayer = [.. Enumerable.Repeat(300 * Mib, 40)];

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [24 * Gib, 0], perLayer, headBytes: Gib));

        Assert.Contains("no memory budget on cuda:1", ex.Message);
    }

    [Fact]
    public void Split_TheLastStageBudgetIsChargedForLmHead_BeforeLayersAreDivided()
    {
        // 20 GiB and 4 GiB with 20000 MB of layers and a 1 GiB head: the whole model fits only because the last stage's
        // layer share is computed after lm_head comes out of its 4 GiB. A split that ignored the head would refuse it.
        long[] perLayer = [.. Enumerable.Repeat(500 * Mib, 40)];

        IReadOnlyList<LlmStagePlan> plan = TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [20 * Gib, 4 * Gib], perLayer, headBytes: Gib);

        Assert.Equal(2, plan.Count);
        Assert.Equal(0, plan[0].StartLayer);
        Assert.Equal(40, plan[1].EndLayer);
        long lastNeed = Gib;
        for (int l = plan[1].StartLayer; l < plan[1].EndLayer; l++) lastNeed += perLayer[l];
        Assert.True(lastNeed <= 4 * Gib, $"last stage needs {lastNeed >> 20} MB against its 4 GiB budget");
    }

    [Fact]
    public void Split_UnevenLayers_AFeasibleBoundaryIsNotRefusedForAProunderOne()
    {
        // Layers of 279/21/80 MiB on budgets of 300/110 MiB with a 10 MiB head: boundary 1 (279 MiB) sits closer to the
        // proportional target but strands the 21 MiB layer on the small card (101 MiB of layers + head > 110 MiB budget).
        // Boundary 2 fits — the search must take it.
        IReadOnlyList<LlmStagePlan> plan = TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [300 * Mib, 110 * Mib],
            [279 * Mib, 21 * Mib, 80 * Mib], headBytes: 10 * Mib);

        Assert.Equal(2, plan.Count);
        Assert.Equal(0, plan[0].StartLayer);
        Assert.Equal(2, plan[0].EndLayer);
        Assert.Equal(2, plan[1].StartLayer);
        Assert.Equal(3, plan[1].EndLayer);
    }

    [Fact]
    public void ExpertOffload_OnlyTheStageWhoseExpertsExceedItsRoom_IsFlagged_WithThatRoomAsBudget()
    {
        // Two stages of two layers: 100 MiB dense and 500 MiB of experts per layer, 1 GiB lm_head on the last stage.
        // cuda:0's 2 GiB leaves 1848 MiB after its dense share — the 1000 MiB of experts fit, no offload. cuda:1's 2 GiB
        // leaves 824 MiB after lm_head and its dense share — the experts do not, so it offloads with that room as budget.
        LlmStagePlan[] plan = [new("cuda:0", 0, 2), new("cuda:1", 2, 4)];
        long[] dense = [.. Enumerable.Repeat(100 * Mib, 4)];
        long[] expert = [.. Enumerable.Repeat(500 * Mib, 4)];

        (bool[] offloaded, long[] budgets) = TextService.PlanQwen4ExpertOffload(plan, [2 * Gib, 2 * Gib], dense, expert, Gib);

        Assert.Equal([false, true], offloaded);
        Assert.Equal(0, budgets[0]);
        Assert.Equal(Gib - 200 * Mib, budgets[1]);
    }

    [Fact]
    public void ExpertOffload_NoStageOffloads_WhenEveryExpertFitsItsRoom()
    {
        LlmStagePlan[] plan = [new("cuda:0", 0, 2), new("cuda:1", 2, 4)];
        long[] dense = [.. Enumerable.Repeat(100 * Mib, 4)];
        long[] expert = [.. Enumerable.Repeat(100 * Mib, 4)];

        (bool[] offloaded, long[] budgets) = TextService.PlanQwen4ExpertOffload(plan, [Gib, 2 * Gib], dense, expert, Gib);

        Assert.Equal([false, false], offloaded);
        Assert.Equal([0L, 0L], budgets);
    }

    [Fact]
    public void ExpertOffload_AStageWithNoRoomLeft_OffloadsWithAZeroBudget()
    {
        // cuda:1's dense share plus lm_head exceeds its budget (room < 0): it still offloads — the clamp keeps the
        // budget at zero and the loader's host-only floor applies — rather than crashing the arithmetic.
        LlmStagePlan[] plan = [new("cuda:0", 0, 2), new("cuda:1", 2, 4)];
        long[] dense = [.. Enumerable.Repeat(100 * Mib, 4)];
        long[] expert = [.. Enumerable.Repeat(100 * Mib, 4)];

        (bool[] offloaded, long[] budgets) = TextService.PlanQwen4ExpertOffload(plan, [Gib, Gib], dense, expert, 2 * Gib);

        Assert.Equal([false, true], offloaded);
        Assert.Equal(0, budgets[1]);
    }

    [Fact]
    public void Residency_TheRealCase_24And12GibCards_KeepEveryExpertResident()
    {
        // 40 layers with 4.5 GiB of dense weights, 20 GiB of routed experts and a 0.6 GiB lm_head, on a 4090 and a 3060 reporting all their
        // memory free: the budgets are 20 and 8 GiB, so the 25.1 GiB fits and no stage caches.
        long[] dense = [.. Enumerable.Repeat(4 * Gib / 40 + Gib / 80, 40)];
        long[] expert = [.. Enumerable.Repeat(Gib / 2, 40)];
        long[] budgets = [LlmPlacement.DeviceBudget(24 * Gib, 24 * Gib, allWeights: true), LlmPlacement.DeviceBudget(12 * Gib, 12 * Gib, allWeights: true)];

        (IReadOnlyList<LlmStagePlan> plan, bool[] offloaded, long[] cache) =
            TextService.PlanQwen4Residency(["cuda:0", "cuda:1"], budgets, dense, expert, headBytes: Gib * 6 / 10);

        Assert.Equal([20 * Gib, 8 * Gib], budgets);
        Assert.Equal([false, false], offloaded);
        Assert.Equal([0L, 0L], cache);
        Assert.Equal(40, plan[1].EndLayer);
        for (int s = 0; s < 2; s++)
        {
            long need = s == 1 ? Gib * 6 / 10 : 0;
            for (int l = plan[s].StartLayer; l < plan[s].EndLayer; l++) need += dense[l] + expert[l];
            Assert.True(need <= budgets[s], $"stage {s} needs {need >> 20} MB against {budgets[s] >> 20} MB");
        }
    }

    [Fact]
    public void Residency_WhenTheWeightsExceedTheBudgets_EachStageDecidesFromItsOwnBudget()
    {
        // 30 GiB of experts no longer fit the 28 GiB of budgets: the ranges follow the dense weights and every stage whose experts exceed its room
        // caches them in that room, with the rest on the host.
        long[] dense = [.. Enumerable.Repeat(4 * Gib / 40 + Gib / 80, 40)];
        long[] expert = [.. Enumerable.Repeat(3 * Gib / 4, 40)];
        long[] budgets = [20 * Gib, 8 * Gib];

        (IReadOnlyList<LlmStagePlan> plan, bool[] offloaded, long[] cache) =
            TextService.PlanQwen4Residency(["cuda:0", "cuda:1"], budgets, dense, expert, headBytes: Gib * 6 / 10);

        Assert.Equal([true, true], offloaded);
        long hostBytes = 0;
        for (int s = 0; s < 2; s++)
        {
            long denseNeed = s == 1 ? Gib * 6 / 10 : 0, expertNeed = 0;
            for (int l = plan[s].StartLayer; l < plan[s].EndLayer; l++) { denseNeed += dense[l]; expertNeed += expert[l]; }
            Assert.True(denseNeed + cache[s] <= budgets[s], $"stage {s}: {denseNeed >> 20} MB dense plus a {cache[s] >> 20} MB cache");
            Assert.True(cache[s] < expertNeed);
            hostBytes += expertNeed - cache[s];
        }
        Assert.True(hostBytes > 0 && hostBytes < 10 * Gib, $"{hostBytes >> 20} MB left on the host");
    }

    [Fact]
    public void Residency_AStageThatFitsWithinTheSlack_CachesInsteadOfBeingRefusedAtPlacement()
    {
        // One layer of 1 GiB dense and 3 GiB of experts per card against a 4 GiB budget: the raw bytes fit, but the plan keeps 512 MiB back for what a
        // load uploads beyond the checkpoint's own sizes, so the experts take the cache path rather than a resident load the trunk could refuse.
        long[] dense = [Gib, Gib];
        long[] expert = [3 * Gib, 3 * Gib];

        (_, bool[] offloaded, long[] cache) = TextService.PlanQwen4Residency(["cuda:0", "cuda:1"], [4 * Gib, 4 * Gib], dense, expert, headBytes: 0);

        Assert.Equal([true, true], offloaded);
        Assert.Equal(4 * Gib - 512 * Mib - Gib, cache[0]);
    }

    [Fact]
    public void Residency_AStageWhoseDenseWeightsDoNotFit_IsRefusedByName()
    {
        long[] dense = [3 * Gib, 3 * Gib];
        long[] expert = [Gib, Gib];

        NotSupportedException ex = Assert.Throws<NotSupportedException>(
            () => TextService.PlanQwen4Residency(["cuda:0", "cuda:1"], [2 * Gib, 2 * Gib], dense, expert, headBytes: 0));

        Assert.Contains("cuda:", ex.Message);
    }

    [Fact]
    public void ByteSplit_CountsTheGatedResidualAtF32_AndLeavesOutWhatNeverReachesADevice()
    {
        static GgufTensorDescriptor Describe(string name, DType dtype, params long[] dims) =>
            new() { Name = name, DType = dtype, Shape = new TensorShape(dims), GgufTypeId = 0, RelativeOffset = 0 };
        GgufTensorDescriptor[] descriptors =
        [
            Describe("token_embd.weight", DType.Q4_K, 256, 1000),
            Describe("per_layer_token_embd.weight", DType.Q4_K, 256, 1000),
            Describe("output.weight", DType.Q4_K, 256, 100),
            Describe("output_hc_down.weight", DType.BF16, 10, 10),
            Describe("blk.1.ffn_gate_exps.weight", DType.Q4_K, 256, 4, 8),
            Describe("blk.1.hc_attn_up.weight", DType.BF16, 10, 10),
            Describe("blk.1.attn_q.weight", DType.Q4_K, 256, 4),
        ];

        (long[] dense, long[] expert, long head) = TextService.Qwen4ByteSplit(descriptors, layers: 2);

        Assert.Equal(0, dense[0]);
        Assert.Equal(400 + Tensor.ComputeByteSize(new TensorShape(256, 4), DType.Q4_K), dense[1]);
        Assert.Equal(Tensor.ComputeByteSize(new TensorShape(256, 4, 8), DType.Q4_K), expert[1]);
        Assert.Equal(Tensor.ComputeByteSize(new TensorShape(256, 100), DType.Q4_K) + 400, head);
    }

    [Fact]
    public void StageLines_NameLayersResidentExpertsCacheAndHostBytes()
    {
        LlmStagePlan[] plan = [new("cuda:0", 0, 2), new("cuda:1", 2, 4)];
        long[] dense = [.. Enumerable.Repeat(100 * Mib, 4)];
        long[] expert = [.. Enumerable.Repeat(500 * Mib, 4)];

        string[] lines = TextService.Qwen4StageLines(plan, [false, true], [0, 512 * Mib], [2 * Gib, 2 * Gib], dense, expert, headBytes: Gib,
            out long cacheBytes, out long requiredBytes);

        Assert.Contains("layers [0,2)", lines[0]);
        Assert.Contains("1000 MB of experts resident, 0 MB on the host", lines[0]);
        Assert.Contains("expert cache 512 MB, 488 MB on the host", lines[1]);
        Assert.Equal(512 * Mib, cacheBytes);
        Assert.Equal(200 * Mib + 1000 * Mib + Gib + 200 * Mib + 512 * Mib, requiredBytes);
    }

    [Fact]
    public void Placement_SplitOffload_AllResident_WhenTheWeightsFit()
    {
        // 40 GB of weights on two 24 GB cards: every expert stays resident, so the plain split is the plan.
        TextPlacement placement = TextPlacementPlanner.Plan(Qwen4Demand(denseGb: 10, expertGb: 30),
            [new TextPlacementDevice("cuda:0", 24 * Gib), new TextPlacementDevice("cuda:1", 24 * Gib)], hostFreeBytes: 64 * Gib,
            TextPlacementMode.Auto);

        Assert.Equal(TextPlacementMode.Split, placement.Mode);
        Assert.True(placement.Feasible);
        Assert.DoesNotContain("offload", placement.Reason);
    }

    [Fact]
    public void Placement_SplitOffload_UnevenCards_CacheWhatFitsAndNameTheRest()
    {
        // 60 GB of weights (20 dense + 40 expert) on 24 + 12 GB cards: the dense split leaves each card room for part of
        // the experts; the reason names every device's cache and the host share.
        TextPlacement placement = TextPlacementPlanner.Plan(Qwen4Demand(denseGb: 20, expertGb: 40),
            [new TextPlacementDevice("cuda:0", 24 * Gib), new TextPlacementDevice("cuda:1", 12 * Gib)], hostFreeBytes: 64 * Gib,
            TextPlacementMode.Auto);

        Assert.Equal(TextPlacementMode.Split, placement.Mode);
        Assert.True(placement.Feasible, placement.Reason);
        Assert.Contains("expert offload", placement.Reason);
        Assert.Contains("cuda:0", placement.Reason);
        Assert.Contains("cuda:1", placement.Reason);
        Assert.Contains("host", placement.Reason);
    }

    [Fact]
    public void Placement_SplitOffload_HostRamShort_StillPlans_AndSaysItStreams()
    {
        // The experts past every cache exceed free RAM: the plan does not refuse — the memory map streams them from storage.
        TextPlacement placement = TextPlacementPlanner.Plan(Qwen4Demand(denseGb: 20, expertGb: 40),
            [new TextPlacementDevice("cuda:0", 24 * Gib), new TextPlacementDevice("cuda:1", 12 * Gib)], hostFreeBytes: 1 * Gib,
            TextPlacementMode.Auto);

        Assert.Equal(TextPlacementMode.Split, placement.Mode);
        Assert.True(placement.Feasible, placement.Reason);
        Assert.Contains("streamed from storage", placement.Reason);
    }

    [Fact]
    public void Placement_SplitOffload_BelowTheCacheFloor_IsRefusedByName()
    {
        // Two cards whose dense split leaves under 512 MiB of expert cache between them: the offload would route
        // nearly every expert to the CPU, so the plan refuses by name.
        TextPlacement placement = TextPlacementPlanner.Plan(Qwen4Demand(denseGb: 26.5, expertGb: 40),
            [new TextPlacementDevice("cuda:0", 15 * Gib), new TextPlacementDevice("cuda:1", 15 * Gib)], hostFreeBytes: 64 * Gib,
            TextPlacementMode.Split);

        Assert.False(placement.Feasible);
        Assert.Contains("expert cache", placement.Reason);
    }

    [Fact]
    public void DemandReader_Qwen4_ChargesDeviceKvForAttentionLayersOnly_AndOffersSplitOffload()
    {
        // The qwen4exp header keys: hyper_connection.count marks the gated residual, whose width the prefill charge must see.
        long? Qwen4Keys(string key) => key switch
        {
            "block_count" => 4,
            "embedding_length" => 256,
            "attention.head_count" => 8,
            "attention.head_count_kv" => 2,
            "attention.key_length" => 32,
            "attention.value_length" => 32,
            "feed_forward_length" => 0,
            "expert_count" => 8,
            "expert_used_count" => 2,
            "expert_feed_forward_length" => 64,
            "expert_shared_feed_forward_length" => 32,
            "hyper_connection.count" => 4,
            _ => null,
        };
        TextTensorInfo expert = new("blk.0.ffn_gate_exps.weight", DType.Q4_K, 8 * 64 * 256);
        TextTensorInfo dense = new("blk.0.attn_q.weight", DType.F32, 256 * 256);
        // Block 3 is the one full-attention layer; blocks 0-2 are Gated DeltaNet layers, whose state stays on the host.
        TextTensorInfo key = new("blk.3.attn_k.weight", DType.F32, 64 * 256);

        TextPlacementDemand demand = TextPlacementDemandReader.FromHeader([expert, dense, key], Qwen4Keys,
            contextTokens: 1024, includeRedundantSplits: false, kvF16: true);

        Assert.True(demand.SplitExpertOffload);
        // One layer, 2 KV heads x 32 head dim, an F32 key and value row each (the cache is F32 whatever kvF16 says).
        Assert.Equal(2 * 2 * 32 * 4, demand.KvBytesPerToken);
        Assert.True(demand.PrefillBytesPerToken > 0);
    }

    /// <summary>The 35B-A3B shape: 40 trunk blocks, 10 of them full attention, 2 KV heads of 256, hidden 2048, indexer top-k 2048 in groups
    /// of 4, plus one draft block that is never run. Each attention layer preallocates K/V for the context (40 KiB a token over the ten) and
    /// at most 2,051 waiting hidden rows: 320 MiB + 160.2 MiB at the planner's 8,192-token floor, and an offload plan's expert cache gives up
    /// exactly that.</summary>
    [Fact]
    public void DemandReader_Qwen4_RealShape_ReservesTheAttentionKvCache_FromTheExpertCache()
    {
        long? Keys(string key) => key switch
        {
            "block_count" => 41,
            "nextn_predict_layers" => 1,
            "embedding_length" => 2048,
            "attention.head_count" => 16,
            "attention.head_count_kv" => 2,
            "attention.key_length" => 256,
            "attention.value_length" => 256,
            "expert_count" => 256,
            "expert_used_count" => 8,
            "expert_feed_forward_length" => 512,
            "hyper_connection.count" => 4,
            "attention.indexer.top_k" => 2048,
            TextPlacementDemandReader.Qwen4CompressRatioKey => 4,
            _ => null,
        };
        List<TextTensorInfo> tensors = [new("blk.0.ffn_gate_exps.weight", DType.Q4_K, 60L << 30), new("blk.0.attn_qkv_gate.weight", DType.Q8_0, 2L << 30)];
        for (int layer = 3; layer < 40; layer += 4) tensors.Add(new($"blk.{layer}.attn_k.weight", DType.Q8_0, 512L * 2048));
        tensors.Add(new("blk.40.attn_k.weight", DType.Q8_0, 512L * 2048));   // the draft block

        TextPlacementDemand demand = TextPlacementDemandReader.FromHeader(tensors, Keys, contextTokens: TextPlacementPlanner.MinContextTokens,
            includeRedundantSplits: false, kvF16: false);
        TextPlacementDemand hostKv = demand with { KvBytesPerToken = 0, KvFixedBytes = 0 };
        TextPlacementDevice card = new("cuda:0", 24 * Gib);
        TextPlacement withKv = TextPlacementPlanner.Plan(demand, [card], hostFreeBytes: 64 * Gib, TextPlacementMode.Offload);
        TextPlacement withoutKv = TextPlacementPlanner.Plan(hostKv, [card], hostFreeBytes: 64 * Gib, TextPlacementMode.Offload);

        long pending = 10L * 2051 * 2048 * 4;
        Assert.Equal(10 * 2 * 2 * 256 * 4, demand.KvBytesPerToken);
        Assert.Equal(pending, demand.KvFixedBytes);
        Assert.Equal(335_544_320L + 168_017_920L, demand.KvBytes);
        Assert.Equal(10 * Qwen4Config.AttentionLayerReserveBytes(8192, 2, 256, 2048, 2048, 4), demand.KvBytes);
        Assert.True(withKv.Feasible, withKv.Reason);
        Assert.Equal(demand.KvBytes, withoutKv.ExpertBudgetBytes - withKv.ExpertBudgetBytes);
        // A longer request reserves more K/V; the waiting rows stay capped.
        TextPlacementDemand longer = TextPlacementDemandReader.FromHeader(tensors, Keys, contextTokens: 4 * TextPlacementPlanner.MinContextTokens,
            includeRedundantSplits: false, kvF16: false);
        Assert.Equal(4 * 335_544_320L + pending, longer.KvBytes);
    }

    [Fact]
    public void KvSplit_Qwen4_ChargesEachFullAttentionLayerInItsOwnStage()
    {
        GgufTensorDescriptor[] descriptors =
        [
            Descriptor("blk.0.attn_qkv_gate.weight", DType.Q8_0, 64, 64),
            Descriptor("blk.1.attn_k.weight", DType.Q8_0, 64, 64),
            Descriptor("blk.3.attn_k.weight", DType.Q8_0, 64, 64),
            Descriptor("blk.4.attn_k.weight", DType.Q8_0, 64, 64),   // a draft block past the 4 trunk layers
            Descriptor("blk.3.attn_q.weight", DType.Q8_0, 64, 64),
        ];

        Assert.Equal([0L, 100L, 0L, 100L], TextService.Qwen4KvSplit(descriptors, 4, 100));
        // The Gated DeltaNet layers hold the conversation marks; the attention layers their caches, not both.
        Assert.Equal([7L, 100L, 7L, 100L], TextService.Qwen4KvSplit(descriptors, 4, 100, 7));
    }

    /// <summary>A qwen4exp-shaped demand: dense and routed-expert bytes, a layer count, and the split-offload capability the reader sets.</summary>
    private static TextPlacementDemand Qwen4Demand(double denseGb = 20, double expertGb = 40) => new(
        (long)(denseGb * Gib), (long)(expertGb * Gib), LayerCount: 40, KvBytesPerToken: 0, ContextTokens: 1024, PrefillBytesPerToken: 1 << 16)
    {
        SplitExpertOffload = true,
    };

    [Fact]
    public void MemoryEstimate_PrefillScalesWithThePleTableWidthTimesTheHeads()
    {
        // ngram_size 3 and 8 heads per ngram give 16 heads, so one row of table width costs 16 total PLE columns per layer, held
        // three times over during prefill, at 4 bytes each.
        const long layers = 4;
        long Prefill(long width) => TextPlacementDemandReader.FromHeader(
            [new TextTensorInfo("per_layer_token_embd.weight", DType.F32, width * 1000, Width: width)], PleKeys, contextTokens: 64,
            includeRedundantSplits: false, kvF16: false).PrefillBytesPerToken;

        Assert.Equal(3 * layers * 128 * 16 * 4, Prefill(256) - Prefill(128));
    }

    /// <summary>The trunk runs a long prompt in bounded passes and computes its per-layer embedding on the host, so the device prefill
    /// charge stops growing with the context: past the pass bound it is flat, and the planner's 8,192-token floor costs under 2 GiB.</summary>
    [Fact]
    public void DemandReader_Qwen4_PrefillChargeIsBoundedByThePassSize()
    {
        long? Keys(string key) => key switch
        {
            "block_count" => 40,
            "embedding_length" => 2048,
            "attention.head_count" => 16,
            "attention.head_count_kv" => 2,
            "attention.key_length" => 256,
            "attention.value_length" => 256,
            "expert_count" => 256,
            "expert_used_count" => 8,
            "expert_feed_forward_length" => 768,
            "hyper_connection.count" => 4,
            "ple.ngram_size" => 3,
            "ple.heads_per_ngram" => 8,
            _ => null,
        };
        TextTensorInfo[] tensors =
        [
            new("blk.0.ffn_gate_exps.weight", DType.Q4_K, 256L * 768 * 2048),
            new("per_layer_token_embd.weight", DType.Q8_0, 128L * 1000, Width: 128),
        ];

        TextPlacementDemand small = TextPlacementDemandReader.FromHeader(tensors, Keys, contextTokens: 64, includeRedundantSplits: false, kvF16: false);
        TextPlacementDemand floor = TextPlacementDemandReader.FromHeader(tensors, Keys, contextTokens: 8192, includeRedundantSplits: false, kvF16: false);
        TextPlacementDemand huge = TextPlacementDemandReader.FromHeader(tensors, Keys, contextTokens: 262_143, includeRedundantSplits: false, kvF16: false);

        // A context under the bound pays per token; past it the charge is flat.
        Assert.Equal(64 * small.PrefillBytesPerToken, small.PrefillBytes);
        Assert.Equal(8192 * floor.PrefillBytesPerToken, floor.PrefillBytes);
        Assert.Equal(huge.PrefillBytesBound, huge.PrefillBytes);
        Assert.True(huge.PrefillBytes < 262_143 * huge.PrefillBytesPerToken);
        Assert.InRange(floor.PrefillBytes, 1L << 30, 2L << 30);
        Assert.InRange(huge.PrefillBytes, 1L << 30, 2L << 30);
        // The host-side per-layer embedding adds nothing: 3 x layers x width per token would be 245,760 floats here.
        Assert.True(floor.PrefillBytesPerToken < 100_000 * sizeof(float));
    }

    [Theory]
    [InlineData(9_593_852_416L, 9_395_240_960L)]
    [InlineData(9_607_811_584L, 9_395_240_960L)]
    [InlineData(100L << 20, 100L << 20)]
    [InlineData(1, 1)]
    public void StableExpertBudget_RoundsDownTo256Mib_SoLoadsAgree(long bytes, long expected) =>
        Assert.Equal(expected, TextService.StableExpertBudget(bytes));

    [Theory]
    [InlineData(TextPlacementMode.Gpu, -1, true, true)]       // the whole model fits: resident experts, device-routed MoE
    [InlineData(TextPlacementMode.Gpu, 0, true, false)]       // a fixed cache size (even zero) asks for the offload
    [InlineData(TextPlacementMode.Gpu, 4096, true, false)]
    [InlineData(TextPlacementMode.Offload, -1, true, false)]  // the planner chose offload
    [InlineData(TextPlacementMode.Gpu, -1, false, false)]     // no CUDA backend: nothing to keep resident
    [InlineData(null, -1, true, false)]                       // no plan: keep the offload
    public void ResidentExperts_OnlyWhenTheWholeModelFitsAndNoCacheSizeIsFixed(TextPlacementMode? mode, int cacheMb, bool cuda, bool expected) =>
        Assert.Equal(expected, TextService.UsesResidentQwen4Experts(mode, cacheMb, cuda));

    [Fact]
    public void HostRam_DraftBlockTensorsAreNotCounted()
    {
        GgufTensorDescriptor trunk = Descriptor("blk.39.ffn_down_exps.weight", DType.Q8_0, 2048, 4096);
        GgufTensorDescriptor[] draft = [Descriptor("blk.40.ffn_down_exps.weight", DType.Q8_0, 2048, 4096), Descriptor("blk.40.nextn.eh_proj.weight", DType.F32, 64, 64)];

        double without = TextService.Qwen4HostRamBytes([trunk], out _, out _);
        double with = TextService.Qwen4HostRamBytes(TextService.Qwen4TrunkDescriptors([trunk, .. draft], 40), out _, out _);

        Assert.Equal(without, with);
    }

    [Fact]
    public void HostRam_PerLayerTableStaysPacked_AndEveryShardCounts()
    {
        // The 35B's PLE table is 128 x 160M quantized: counted as F32 it would be ~82 GB, the refusal seen on the 3060 box.
        GgufTensorDescriptor embedding = Descriptor("token_embd.weight", DType.Q8_0, 2048, 248_320);
        GgufTensorDescriptor ple = Descriptor("per_layer_token_embd.weight", DType.Q8_0, 128, 160_003_584);
        GgufTensorDescriptor shardTwo = Descriptor("blk.0.ffn_down_exps.weight", DType.Q8_0, 2048, 4096);

        double required = TextService.Qwen4HostRamBytes([embedding, ple, shardTwo], out double packed, out double expanded);

        Assert.Equal(Tensor.ComputeByteSize(embedding.Shape, embedding.DType) + Tensor.ComputeByteSize(ple.Shape, ple.DType)
            + Tensor.ComputeByteSize(shardTwo.Shape, shardTwo.DType), (long)packed);
        Assert.Equal(2048L * 248_320 * 4, (long)expanded);
        Assert.True(required > packed, "the headroom multiplier applies to the packed size");
        Assert.True(required < 2 * packed + expanded, "the PLE table is not counted as F32");
    }

    private static GgufTensorDescriptor Descriptor(string name, DType dtype, long rows, long cols) => new()
    {
        Name = name, DType = dtype, Shape = new TensorShape(rows, cols), GgufTypeId = 0, RelativeOffset = 0,
    };

    /// <summary>Reads the header keys the demand reader asks for, without the qwen4exp prefix (the reader strips it).</summary>
    private static long? PleKeys(string key) => key switch
    {
        "block_count" => 4,
        "embedding_length" => 64,
        "attention.head_count" => 4,
        "attention.head_count_kv" => 2,
        "attention.key_length" => 16,
        "attention.value_length" => 16,
        "feed_forward_length" => 32,
        "ple.ngram_size" => 3,
        "ple.heads_per_ngram" => 8,
        _ => null,
    };

    [Qwen4TinyFact]
    public async Task ChatReply_RunsThroughTextServiceOnTheCpu()
    {
        string path = WriteTokenizedTiny();
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }],
            Device = "cpu",
            Temperature = 0,
            MaxTokens = 2,
        };

        TextResult result = await engine.Text.GenerateAsync(spec, request);

        Assert.True(result.PromptTokens > 0, "the chat template produced no prompt tokens");
        Assert.True(result.CompletionTokens >= 1, "the trunk produced no reply token");
        Assert.True(result.PrefillMilliseconds > 0, "the SSM route reported no prefill time, so the CLI and the API cannot report a speed");
    }

    /// <summary>A second turn whose prompt starts with the first turn's prefills only its new tokens: the usage reports the rest as cached, and
    /// its greedy reply is a fresh engine's reply to the same second turn (the token-level equality of the reused state is LLM.Tests'
    /// Qwen4PrefixReuseTests, to the bit).</summary>
    [Qwen4TinyFact]
    public async Task SecondTurn_ReusesTheFirstTurnsPrefix()
    {
        string path = WriteTokenizedTiny();
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        TextRequest first = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }],
            Device = "cpu",
            Temperature = 0,
            MaxTokens = 3,
        };
        using InferenceEngine engine = new("cpu");
        TextResult one = await engine.Text.GenerateAsync(spec, first);
        Assert.Equal(0, one.CachedPromptTokens);
        TextRequest second = first with
        {
            Messages = [.. first.Messages, new TextMessage { Role = TextRole.Assistant, Content = one.Text },
                new TextMessage { Role = TextRole.User, Content = "and then?" }],
        };
        TextResult two = await engine.Text.GenerateAsync(spec, second);
        Assert.True(two.CachedPromptTokens >= one.PromptTokens - 16,
            $"the second turn reused {two.CachedPromptTokens} of the first prompt's {one.PromptTokens} tokens");
        Assert.True(two.CachedPromptTokens < two.PromptTokens);

        using InferenceEngine freshEngine = new("cpu");
        TextResult fresh = await freshEngine.Text.GenerateAsync(spec, second);
        Assert.Equal(0, fresh.CachedPromptTokens);
        Assert.Equal(fresh.Text, two.Text);
        Assert.Equal(fresh.CompletionTokens, two.CompletionTokens);
    }

    /// <summary>A chat of <paramref name="turns"/>: user turns with a fixed assistant reply between them (the tiny trunk's own replies decode to
    /// no text), greedy, three reply tokens.</summary>
    private static TextRequest Chat(string device, params string[] turns)
    {
        List<TextMessage> messages = [];
        for (int i = 0; i < turns.Length; i++)
        {
            if (i > 0) messages.Add(new TextMessage { Role = TextRole.Assistant, Content = $"reply {i}" });
            messages.Add(new TextMessage { Role = TextRole.User, Content = turns[i] });
        }
        return new TextRequest { Messages = messages, Device = device, Temperature = 0, MaxTokens = 3 };
    }

    /// <summary>The follow-up cases on one engine, each against what it may reuse: an appended turn and a tool-style round (a later turn that
    /// replaces the last reply) reuse the conversation; a regenerated reply (the same prompt) goes back one token; an edit two turns back goes
    /// back to that turn's mark; a different conversation in between, another tenant, another prefix key, an image prompt and an unload all
    /// start over; a reply cancelled mid-way is still reused.</summary>
    [Qwen4TinyFact]
    public async Task FollowUps_ReuseExactlyWhatTheyMay()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        WriteTinyMmproj(Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf"), TinyHidden);
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        using InferenceEngine engine = new("cpu");
        async Task<TextResult> Ask(TextRequest request) => await engine.Text.GenerateAsync(spec, request);

        TextResult a1 = await Ask(Chat("cpu", "first question about apples"));
        Assert.Equal(0, a1.CachedPromptTokens);
        const int Lead = 16;   // Qwen4SsmModel.MarkLead: each prompt's mark sits this many tokens before its end
        // An appended turn: the first prompt is reused up to its mark (the reply as rendered differs from the ids generated).
        TextResult a2 = await Ask(Chat("cpu", "first question about apples",
            "second question about pears, plums, cherries and the other fruits of the orchard"));
        Assert.InRange(a2.CachedPromptTokens, a1.PromptTokens - Lead, a2.PromptTokens - 1);
        // The same prompt again (a regenerated reply): back to its mark.
        TextResult again = await Ask(Chat("cpu", "first question about apples",
            "second question about pears, plums, cherries and the other fruits of the orchard"));
        Assert.Equal(again.PromptTokens - Lead, again.CachedPromptTokens);
        // A third turn, then an edit of the second: back to the first prompt's mark.
        TextResult a3 = await Ask(Chat("cpu", "first question about apples",
            "second question about pears, plums, cherries and the other fruits of the orchard",
            "third question about plums, figs and the summer harvest in the valley"));
        Assert.True(a3.CachedPromptTokens >= a2.PromptTokens - Lead, $"third turn reused {a3.CachedPromptTokens}");
        TextResult edited = await Ask(Chat("cpu", "first question about apples",
            "an edited second question about something else entirely, with more words",
            "third question about plums, figs and the summer harvest in the valley"));
        Assert.Equal(a1.PromptTokens - Lead, edited.CachedPromptTokens);

        // A different conversation in between: the state is that conversation's, so the old one starts over.
        TextResult b1 = await Ask(Chat("cpu", "an unrelated conversation about the weather"));
        Assert.Equal(0, b1.CachedPromptTokens);
        TextResult backToA = await Ask(Chat("cpu", "first question about apples",
            "second question about pears, plums, cherries and the other fruits of the orchard"));
        Assert.Equal(0, backToA.CachedPromptTokens);

        // Another tenant or another prefix key does not start from this state, even with the same prompt.
        TextRequest same = Chat("cpu", "first question about apples",
            "second question about pears, plums, cherries and the other fruits of the orchard");
        Assert.Equal(0, (await Ask(same with { TenantId = "someone-else" })).CachedPromptTokens);
        Assert.Equal(0, (await Ask(same with { PrefixCacheKey = "chat-2" })).CachedPromptTokens);
        Assert.Equal(0, (await Ask(same)).CachedPromptTokens);

        // An image prompt starts its own sequence, and the text turn after it starts over.
        await Ask(ImageRequest("cpu"));
        Assert.Equal(0, (await Ask(same)).CachedPromptTokens);

        // A reply cancelled after its first token: the state holds the prompt and that token, and the follow-up reuses the prompt.
        using (CancellationTokenSource cancel = new())
        {
            try
            {
                await foreach (TextChunk chunk in engine.Text.StreamAsync(spec, same with { MaxTokens = 50 }, cancel.Token))
                    if (chunk.Kind != TextChunkKind.Status) cancel.Cancel();
            }
            catch (OperationCanceledException)
            {
            }
        }
        TextResult afterCancel = await Ask(Chat("cpu", "first question about apples",
            "second question about pears, plums, cherries and the other fruits of the orchard", "after the cancel"));
        Assert.True(afterCancel.CachedPromptTokens >= a2.PromptTokens - Lead, $"reused {afterCancel.CachedPromptTokens} after a cancelled reply");

        // Unloading drops the state: AlwaysFreeMemory unloads after the request, and the next load starts over.
        await Ask(same with { AlwaysFreeMemory = true });
        Assert.Equal(0, (await Ask(same)).CachedPromptTokens);
    }

    /// <summary><c>vram.textPrefixReuse=false</c> prefills every prompt in full: the follow-up reuses nothing, and on again it reuses.</summary>
    [Qwen4TinyFact]
    public async Task PrefixReuseOff_PrefillsEveryPromptInFull()
    {
        string path = WriteTokenizedTiny();
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        using InferenceEngine engine = new("cpu");
        const string Opening = "first question about apples, pears, plums, cherries and the other fruits of the orchard in the valley";
        TextRequest first = Chat("cpu", Opening), second = Chat("cpu", Opening, "and then what?");
        KnobStore.Set(EngineKnobs.TextPrefixReuse, false);
        try
        {
            await engine.Text.GenerateAsync(spec, first);
            Assert.Equal(0, (await engine.Text.GenerateAsync(spec, second)).CachedPromptTokens);
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.TextPrefixReuse);
        }
        await engine.Text.GenerateAsync(spec, first);
        Assert.True((await engine.Text.GenerateAsync(spec, second)).CachedPromptTokens > 0);
    }

    /// <summary>An ordinary request plans the load exactly as before the reply allowance existed (prompt, reply limit and the floor), for every
    /// prompt size and every common reply limit; only a reply limit past the allowance is cut, so it cannot size the whole load.</summary>
    [Theory]
    [InlineData(1_000)]
    [InlineData(6_000)]
    [InlineData(30_000)]
    public void PlannedContext_OrdinaryRequests_MatchThePlanBeforeTheAllowance(int promptTokens)
    {
        KnobStore.Set(EngineKnobs.TextContextTokens, 0);
        try
        {
            TextMessage[] prompt = [new TextMessage { Role = TextRole.User, Content = new string('a', promptTokens * 3) }];
            foreach (int maxTokens in new[] { 256, 4096, 32_768 })
            {
                TextRequest request = new() { Messages = prompt, MaxTokens = maxTokens };
                Assert.Equal(PlanBeforeAllowance(request), TextService.PlannedContextTokens(request));
            }
            TextRequest extreme = new() { Messages = prompt, MaxTokens = 1_000_000 };
            Assert.True(TextService.PlannedContextTokens(extreme) < PlanBeforeAllowance(extreme), "an extreme reply limit still sizes the load");
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.TextContextTokens);
        }

        // The planned context as main computed it (prompt at three characters a token, 64 tokens of template, the whole reply limit, the floor).
        static int PlanBeforeAllowance(TextRequest r)
        {
            long chars = r.Messages.Sum(static m => (long)(m.Content?.Length ?? 0));
            return (int)Math.Clamp(chars / 3 + 64 + Math.Max(0, r.MaxTokens), TextPlacementPlanner.MinContextTokens, 1 << 20);
        }
    }

    [Fact]
    public void CappedContext_UsesFullReplyAndPadding_AndWarmReuseNeverExceedsTheAdmittedRows()
    {
        Directory.CreateDirectory(_root);
        string path = Path.Combine(_root, "context.gguf");
        using (GgufWriter writer = new(path))
        {
            writer.SetMetadata("general.architecture", "qwen4exp");
            writer.SetMetadata("qwen4exp.hyper_connection.count", 2u);
            writer.SetMetadata("qwen4exp.embedding_length", 1024u);
            writer.SetMetadata("qwen4exp.context_length", 65_536u);
            writer.SetMetadata("qwen4exp.block_count", 1u);
            writer.SetMetadata("qwen4exp.attention.recurrent_layers", new[] { false });
            writer.SetMetadata("qwen4exp.attention.head_count_kv", 1u);
            writer.SetMetadata("qwen4exp.attention.key_length", 2u);
            writer.SetMetadata("qwen4exp.attention.indexer.top_k", 4096u);
            writer.SetMetadata("qwen4exp.attention.indexer.key_length", 1u);
            writer.Flush();
        }
        using GgufLoader probe = new();
        probe.Load(path);
        TextRequest request = new() { Messages = [], RawTokenIds = [1, 2, 3], MaxTokens = 40_000 };
        KnobStore.Set(EngineKnobs.TextContextTokens, 0);
        try
        {
            int normal = TextService.PlannedContextTokens(request);
            Assert.True(normal < request.MaxTokens);
            (int? prompt, int rows) = TextService.Qwen4ContextForAdmission(probe.Metadata, request, normal);
            Assert.Equal(3, prompt);
            Assert.Equal(40_011, rows);
            Assert.Equal(40_012, Qwen4Config.AttentionCacheRows(rows, 4));
            // Five logical tokens fill two pages. Only K/V and indexer storage round to eight rows.
            Assert.Equal(8L * 16 + (8 + 2) * 4 + 5 * 1024 * 4,
                TextService.Qwen4AttentionReserveBytes(probe.Metadata, 5));
            TextPlacement loaded = new(TextPlacementMode.Split, true, ["cuda:1", "cuda:3"], 0, 8 * Gib, 12 * Gib, "split");
            TextPlacement warm = TextService.CheckQwen4Context(loaded, prompt, request.MaxTokens, 65_536, rows);
            Assert.True(warm.Feasible);
            Assert.Equal(rows, warm.ContextTokens);
            Assert.Equal(loaded.RequiredBytes, warm.RequiredBytes);
            TextPlacement larger = TextService.CheckQwen4Context(loaded, prompt, request.MaxTokens + 1, 65_536, rows);
            Assert.False(larger.Feasible);
            Assert.Contains("Unload", larger.Reason);
            Assert.Equal(request.MaxTokens + 1, larger.MaxNewTokens);

            // The model window can absorb the padding at the boundary, never the requested reply.
            Assert.True(TextService.CheckQwen4Context(loaded, 1, 65_535, 65_536, 65_536).Feasible);
            Assert.False(TextService.CheckQwen4Context(loaded, 1, 65_536, 65_536, 65_536).Feasible);
            Assert.Throws<ArgumentException>(() =>
                TextService.Qwen4ContextForAdmission(probe.Metadata, request with { MaxTokens = 65_536 }, normal));
            KnobStore.Set(EngineKnobs.TextContextTokens, 8192);
            Assert.Throws<ArgumentException>(() => TextService.Qwen4ContextForAdmission(probe.Metadata, request, 8192));
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.TextContextTokens);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void UncappedDemandIncludesPhysicalPagesAndMatchesTheStageCostsBeforeWarmReuse(bool recurrent)
    {
        Directory.CreateDirectory(_root);
        string path = Path.Combine(_root, "physical-cache.gguf");
        using (GgufWriter writer = new(path))
        {
            writer.SetMetadata("general.architecture", "qwen4exp");
            writer.SetMetadata("qwen4exp.block_count", recurrent ? 2u : 1u);
            writer.SetMetadata("qwen4exp.attention.recurrent_layers", recurrent ? new[] { false, true } : new[] { false });
            writer.SetMetadata("qwen4exp.embedding_length", 32u);
            writer.SetMetadata("qwen4exp.attention.head_count", 2u);
            writer.SetMetadata("qwen4exp.attention.head_count_kv", 1u);
            writer.SetMetadata("qwen4exp.attention.key_length", 2u);
            writer.SetMetadata("qwen4exp.attention.indexer.top_k", 8u);
            writer.SetMetadata("qwen4exp.attention.indexer.key_length", 3u);
            using Tensor weight = new(new TensorShape(2, 32), DType.F32);
            writer.AddTensor("blk.0.attn_k.weight", weight);
            if (recurrent)
            {
                writer.SetMetadata("qwen4exp.ssm.conv_kernel", 4u);
                writer.SetMetadata("qwen4exp.ssm.group_count", 1u);
                writer.SetMetadata("qwen4exp.ssm.state_size", 2u);
                writer.SetMetadata("qwen4exp.ssm.time_step_rank", 2u);
                writer.SetMetadata("qwen4exp.ssm.inner_size", 8u);
                writer.AddTensor("blk.1.ssm_in.weight", weight);
            }
            writer.Flush();
        }

        // Older headers omit compress_ratios. Five logical tokens need two four-token pages.
        const int Context = 5;
        long attention = 8 * 2 * 2 * 4 + (8 + 2) * 3 * 4 + Context * 32 * 4;
        long marks = recurrent ? Qwen4Model.DeviceStateCopies * Qwen4Config.DeltaNetStateBytes(4, 1, 2, 2, 4) : 0;
        TextPlacementDemand demand = TextPlacementDemandReader.FromGguf(path, Context, false, false);
        Assert.Equal(attention + marks, demand.KvBytes);
        using GgufLoader probe = new();
        probe.Load(path);
        Assert.Equal(attention, TextService.Qwen4AttentionReserveBytes(probe.Metadata, Context));
        Assert.Equal(marks, TextService.Qwen4StateMarkBytes(probe.Metadata));
        Assert.Equal(demand.KvBytes, TextService.Qwen4KvSplit(probe.Descriptors.Values, demand.LayerCount, attention, marks).Sum());
    }

    [Fact]
    public void CappedContext_ToolsAloneRenderTheSamePromptOnColdAndWarmRequests()
    {
        using IDisposable knobs = KnobProfile.Create("qwen4-tools").With(EngineKnobs.TextContextTokens, 0).Push();
        Directory.CreateDirectory(_root);
        string path = Path.Combine(_root, "tools-only.gguf");
        const int Window = 65_536;
        using (GgufWriter writer = new(path))
        {
            writer.SetMetadata("general.architecture", "qwen4exp");
            writer.SetMetadata("qwen4exp.hyper_connection.count", 2u);
            writer.SetMetadata("qwen4exp.embedding_length", 1024u);
            writer.SetMetadata("qwen4exp.context_length", (uint)Window);
            string[] tokens = new string[257];
            for (int i = 0; i < 256; i++) tokens[i] = ByteLevelCodec.EncodeBytes([(byte)i]);
            tokens[256] = "hi";
            writer.SetMetadata("tokenizer.ggml.model", "gpt2");
            writer.SetMetadata("tokenizer.ggml.tokens", tokens);
            writer.SetMetadata("tokenizer.ggml.merges", new[] { "h i" });
            writer.Flush();
        }
        using GgufLoader probe = new();
        probe.Load(path);
        TextRequest request = new()
        {
            Messages = [], EnableThinking = false, Memory = new() { VramLimit = "8GiB" },
            Tools = [new ToolDefinition { Name = "lookup", Description = new string('x', 9000) }],
        };
        ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(probe.Metadata);
        LLM.ChatTemplates.ChatTemplateEncoderAdapter template = new(new Qwen4ConversationEncoder());
        GenerationRequest generation = TextService.BuildRequest(request, false, tokenizer, false, "qwen4exp");
        int rendered = PromptBuilder.BuildPromptIds(generation, tokenizer, template).Length;
        int configured = TextService.PlannedContextTokens(request);
        Assert.True(rendered > configured);
        (int? prompt, int rows) = TextService.Qwen4ContextForAdmission(probe.Metadata, request, configured);
        Assert.Equal(rendered, prompt);
        Assert.Equal(rendered + request.MaxTokens + 8, rows);

        TextPlacement loaded = new(TextPlacementMode.Gpu, true, ["cuda:0"], 0, Gib, 8 * Gib, "resident");
        TextPlacement Check(TextRequest work, int reserved, bool preview) =>
            TextService.Qwen4ReuseContextForAdmission(loaded, work, tokenizer, template, Window, reserved, preview, out _);
        TextPlacement denied = Check(request, configured, true);
        Assert.False(denied.Feasible);
        Assert.Equal(denied, Check(request, configured, false));
        TextPlacement fits = Check(request, rows, true);
        Assert.True(fits.Feasible);
        Assert.Equal(rendered, fits.PromptTokens);
        Assert.Equal(fits, Check(request, rows, false));

        TextRequest empty = request with { Tools = [] };
        Assert.Null(TextService.Qwen4ContextForAdmission(probe.Metadata, empty, configured).Prompt);
        Assert.Same(loaded, Check(empty, configured, true));

        // Even with no turns, a generation request renders a template with an assistant prefix.
        TextRequest replyOnly = empty with { MaxTokens = 9000, Memory = new() { VramReserve = "2GiB" } };
        Assert.True(replyOnly.Memory.ConstrainsVram);
        Assert.False(new MemoryPolicy { VramReserve = "0" }.ConstrainsVram);
        (int? prefix, int reservedRows) = TextService.Qwen4ContextForAdmission(probe.Metadata, replyOnly, configured);
        Assert.True(prefix > 0);
        Assert.Equal(prefix + replyOnly.MaxTokens + 8, reservedRows);
        Assert.Equal(prefix, Check(replyOnly, reservedRows, true).PromptTokens);
        Assert.Equal(Check(replyOnly, reservedRows, true), Check(replyOnly, reservedRows, false));
    }

    [Fact]
    public void CappedContext_RejectsUnprofiledImageTowerBeforeTokenization()
    {
        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            TextService.Qwen4ContextForAdmission(new GgufMetadata(), ImageRequest("cuda:0"), 8192));
        Assert.Contains("image tower", error.Message);
    }

    /// <summary>A <c>max_tokens</c> below 1 is refused by name rather than read as a default (<see cref="ReplyBudget"/> cuts one past the
    /// context instead; its tests cover the cut).</summary>
    [Qwen4TinyFact]
    public async Task MaxTokens_BelowOne_IsRefusedByName()
    {
        string path = WriteTokenizedTiny();
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }], Device = "cpu", Temperature = 0, MaxTokens = 2,
        };

        HartsyInferenceException zero = await Assert.ThrowsAsync<HartsyInferenceException>(
            () => engine.Text.GenerateAsync(spec, request with { MaxTokens = 0 }));
        HartsyInferenceException negative = await Assert.ThrowsAsync<HartsyInferenceException>(
            () => engine.Text.GenerateAsync(spec, request with { MaxTokens = -3 }));
        TextResult fine = await engine.Text.GenerateAsync(spec, request);

        Assert.Contains("max_tokens must be at least 1; got 0", zero.Message, StringComparison.Ordinal);
        Assert.Contains("got -3", negative.Message, StringComparison.Ordinal);
        Assert.True(fine.CompletionTokens >= 1, "a request in range after the refusals produced no token");
    }

    /// <summary>A follow-up that outgrows the reserved context keeps the conversation: the caches grow in place, the follow-up prefills only
    /// its new tokens, the note says so, and its logits are, to the bit, those of a model reserved for the longer context running the same
    /// calls. Without the room the growth is refused by name and the conversation is dropped (a full prefill), with the reason in the note.</summary>
    [Qwen4TinyFact]
    public void ReusePastTheReserve_GrowsTheCaches_OrDropsByName()
    {
        string path = WriteTokenizedTiny();
        using IBackend cpu = new CpuBackend();
        using Qwen4SsmModel small = Qwen4SsmModel.Load(path, cpu, new Qwen4LoadOptions { ReservedContextTokens = 64 });
        using Qwen4SsmModel large = Qwen4SsmModel.Load(path, cpu, new Qwen4LoadOptions { ReservedContextTokens = 16_384 });
        Random random = new(9);
        int vocab = small.VocabSize;
        int[] first = [.. Enumerable.Range(0, 40).Select(_ => random.Next(vocab))];
        int[] reply = [.. Enumerable.Range(0, 5).Select(_ => random.Next(vocab))];
        int[] second = [.. first, .. reply, .. Enumerable.Range(0, 40).Select(_ => random.Next(vocab))];

        float[] Turns(Qwen4SsmModel model, out int keptSecond)
        {
            Assert.Equal(0, model.ReusePrefix(first, 8, "conversation"));
            model.ForwardLastLogits(cpu, first);
            foreach (int id in reply) model.ForwardLastLogits(cpu, [id]);
            keptSecond = model.ReusePrefix(second, 8, "conversation");
            return model.ForwardLastLogits(cpu, second[keptSecond..]);
        }

        float[] grown = Turns(small, out int keptGrown);
        Assert.Equal(first.Length + reply.Length, keptGrown);
        Assert.Contains("grew the attention caches 64 -> ", small.LastReuseNote);
        Assert.Contains($"kept {keptGrown} cached tokens", small.LastReuseNote);
        float[] roomy = Turns(large, out int keptRoomy);
        Assert.Equal(keptGrown, keptRoomy);
        Assert.Null(large.LastReuseNote);
        Assert.Equal(roomy, grown);

        // No room: the growth is refused with the numbers and the follow-up prefills in full.
        using Qwen4SsmModel tight = Qwen4SsmModel.Load(path, cpu, new Qwen4LoadOptions { ReservedContextTokens = 64 });
        tight.Trunk.GrowRoomForTest = 0;
        tight.ReusePrefix(first, 8, "conversation");
        tight.ForwardLastLogits(cpu, first);
        foreach (int id in reply) tight.ForwardLastLogits(cpu, [id]);
        Assert.Equal(0, tight.ReusePrefix(second, 8, "conversation"));
        Assert.StartsWith("dropped the held conversation: growing the attention caches from 64 to ", tight.LastReuseNote);
        Assert.Contains("MB on", tight.LastReuseNote);
    }

    /// <summary>Without its mmproj sidecar the model has no tower, so an image is refused by name rather than dropped.</summary>
    [Qwen4TinyFact]
    public async Task ImageInput_WithoutASidecar_IsRefusedByName()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };

        Exception ex = await Assert.ThrowsAnyAsync<Exception>(() => engine.Text.GenerateAsync(spec, ImageRequest("cpu")));

        Assert.False(TextService.InputCapabilities(path).Images);
        Assert.Contains("needs its Qwen3-VL mmproj sidecar", ex.Message);
    }

    /// <summary>The tiny trunk with a synthetic Qwen3-VL mmproj beside it: the sidecar loads, the capability reports images, and an image
    /// request runs through the text service's Qwen4 image path on the CPU.</summary>
    [Qwen4TinyFact]
    public async Task ImageInput_WithItsSidecar_RunsThroughTextServiceOnTheCpu()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        WriteTinyMmproj(Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf"), TinyHidden);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        ConcurrentQueue<string> log = new();
        Logs.SetLogger((_, message) => log.Enqueue(message));
        TextResult result, textOnly;
        TextUsage streamed = default;
        try
        {
            result = await engine.Text.GenerateAsync(spec, ImageRequest("cpu"));
            await foreach (TextChunk chunk in engine.Text.StreamAsync(spec, ImageRequest("cpu")))
                if (chunk.Kind == TextChunkKind.Usage) streamed = chunk.Usage!.Value;
            textOnly = await engine.Text.GenerateAsync(spec, ImageRequest("cpu") with { Messages = [new TextMessage { Role = TextRole.User, Content = "what is this?" }] });
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }

        // The random tiny trunk's reply ids decode to no text (filler vocabulary), so the checks are that the image went through the tower and
        // the prefill (an 8x8 picture resizes to the 256x256 lower bound, a merged 8x8 grid of 64 placeholders) and that the generated ids are
        // counted as ids, not re-read from the empty text.
        Assert.True(TextService.InputCapabilities(path).Images);
        Assert.True(result.CompletionTokens >= 1, $"the image route reported {result.CompletionTokens} completion tokens (stop {result.Stop})");
        if (result.Stop == StopReason.Length) Assert.Equal(ImageRequest("cpu").MaxTokens, result.CompletionTokens);
        Assert.Contains(log, m => m.Contains("vision 'mmproj-tiny-qwen4exp-f32.gguf'", StringComparison.Ordinal));
        Assert.Contains(log, m => m.Contains("[Qwen4VlGenerator] image grid 8x8 (64 tokens)", StringComparison.Ordinal));

        // The reported prompt length is the row count the prefill consumed (the generator logs it): the text tokens plus the 64 image rows.
        int prefilled = int.Parse(System.Text.RegularExpressions.Regex.Match(
            log.First(m => m.Contains("[Qwen4VlGenerator] image grid", StringComparison.Ordinal)), @"prompt (\d+) tokens").Groups[1].Value);
        Assert.Equal(prefilled, result.PromptTokens);
        Assert.True(result.PromptTokens > textOnly.PromptTokens + 60, $"image prompt {result.PromptTokens} vs text-only {textOnly.PromptTokens}");
        Assert.Equal(result.PromptTokens, streamed.PromptTokens);
        Assert.Equal(result.CompletionTokens, streamed.CompletionTokens);

        // The image route times its prefill (the tower included) and decode, as the text route does, so both replies and the log report rates.
        Assert.True(result.PrefillMilliseconds > 0 && streamed.PrefillMilliseconds > 0,
            $"prefill {result.PrefillMilliseconds} ms, streamed {streamed.PrefillMilliseconds} ms");
        Assert.True(result.Usage.PromptTokensPerSecond > 0);
        if (result.CompletionTokens > 1) Assert.True(result.DecodeMilliseconds > 0 && result.Usage.DecodeTokensPerSecond > 0,
            $"decode {result.DecodeMilliseconds} ms");
        Assert.Contains(log, m => m.Contains($"[TextService] Request: prompt_tokens {result.PromptTokens} (cached 0), ttft_ms",
            StringComparison.Ordinal));
    }

    /// <summary>The GGUF mmproj tower and the image prefill on CUDA against the CPU (F32 both sides; tolerance 1e-3, stated before the run): the
    /// synthetic Qwen3-VL tower's rows, then <see cref="Qwen4SsmModel.PrefillWithImages"/> logits on the tokenized tiny trunk. Then an image
    /// request runs through the text service on cuda:0. Control: blank image rows move the logits.</summary>
    [Qwen4TinyCudaFact]
    [Trait("Category", "GpuIntegration")]
    public async Task Cuda_GgufTowerAndImagePrefill_MatchTheCpu_AndRunThroughTextService()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        string mmproj = Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf");
        WriteTinyMmproj(mmproj, TinyHidden);
        byte[] rgb = BlankImage().Rgb;
        float[] cpuRows, cpuLogits;
        using (IBackend cpu = new CpuBackend()) (cpuRows, cpuLogits, _) = ImagePrefill(cpu, path, mmproj, rgb);
        float[] rows, logits, blank;
        using (CudaBackend cuda = GpuDevices.OpenCuda()) (rows, logits, blank) = ImagePrefill(cuda, path, mmproj, rgb);
        Qwen4VisionParityTests.AssertClose("GGUF tower rows, CUDA vs CPU", cpuRows, rows, 1e-3f);
        Qwen4VisionParityTests.AssertClose("image prefill logits, CUDA vs CPU", cpuLogits, logits, 1e-3f);
        float moved = 0;
        for (int i = 0; i < blank.Length; i++) moved = Math.Max(moved, MathF.Abs(blank[i] - logits[i]));
        Assert.True(moved > 1e-3f, $"blank image rows moved the logits by only {moved:E3}; the image control has no power");

        using InferenceEngine engine = new("cuda:0");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        ConcurrentQueue<string> log = new();
        Logs.SetLogger((_, message) => log.Enqueue(message));
        try
        {
            TextResult result = await engine.Text.GenerateAsync(spec, ImageRequest("cuda:0"));
            Assert.True(result.CompletionTokens >= 1, "the CUDA image route produced no reply token");
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
        Assert.Contains(log, m => m.Contains("[Qwen4VlGenerator] image grid 8x8 (64 tokens)", StringComparison.Ordinal));
    }

    /// <summary>The GGUF tower's rows for <paramref name="rgb"/> (8x8) on <paramref name="backend"/>, and the tokenized tiny trunk's next-token
    /// logits for a prompt that holds them, then for the same prompt with blank rows.</summary>
    private static (float[] Rows, float[] Logits, float[] Blank) ImagePrefill(IBackend backend, string path, string mmproj, byte[] rgb)
    {
        const int ImagePad = 248056;
        using Qwen3VlEncoder tower = Qwen3VlEncoder.Load(mmproj);
        using Tensor px = tower.PreprocessImage(rgb, 8, 8);
        Qwen4ImageFeatures features = Qwen4VisionInput.Encode(backend, tower, px, tower.PatchSize, tower.Merge);
        int[] ids = [248053, .. Enumerable.Repeat(ImagePad, features.Tokens), 248054, 104, 105];
        int[] positions = MRopePositions.Build(ids, ImagePad, [features.Grid], out _);
        bool device = !backend.Device.IsCpu;
        using SsmLanguageModel ssm = SsmLanguageModel.LoadQwen4Gguf(path, backend, new Qwen4LoadOptions { ResidentWeights = device, PreloadExperts = device });
        Qwen4SsmModel model = (Qwen4SsmModel)ssm.Model;
        float[] logits = model.PrefillWithImages(ids, ImagePad, features.Rows, positions);
        float[] blank = model.PrefillWithImages(ids, ImagePad, new float[features.Rows.Length], positions);
        return (features.Rows, logits, blank);
    }

    /// <summary>A Qwen3-VL sidecar beside the model changes nothing a load plans: the split plan (ranges, which stages cache their experts, each
    /// cache's budget, the byte split behind the stage lines), the planner's demand and its single-card resident and offload decisions with
    /// their expert budget, the resident load's options and the expert-cache size. The capability probe still reports images.</summary>
    [Qwen4TinyFact]
    public void Placement_WithTheSidecar_IsByteIdenticalToWithout()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        const int Context = 4096;
        Snapshot without = PlanSnapshot(path, Context);
        Assert.False(TextService.InputCapabilities(path).Images);

        WriteTinyMmproj(Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf"), TinyHidden);
        Snapshot with = PlanSnapshot(path, Context);

        Assert.True(TextService.InputCapabilities(path).Images);
        Assert.Equal(without.Split, with.Split);
        Assert.Equal(without.Demand, with.Demand);
        Assert.Equal(without.Decisions, with.Decisions);
        Assert.Equal(TextService.Qwen4ResidentLoadOptions(Context), new Qwen4LoadOptions { ResidentWeights = true, PreloadExperts = true, ReservedContextTokens = Context });
        Assert.Equal(3L << 30, TextService.Qwen4ExpertCacheBudget((3L << 30) + Mib, -1));
        Assert.Equal(700 * Mib, TextService.Qwen4ExpertCacheBudget(3L << 30, 700));
    }

    /// <summary><c>vram.textContextTokens</c> is the context every load plans for when set; unset, the loading request's prompt and reply limit
    /// decide it, at least 8,192 tokens, the reply limit counting up to <see cref="TextService.PlannedReplyAllowance"/>.</summary>
    [Fact]
    public void PlannedContext_IsTheSettingWhenSet()
    {
        TextRequest request = new() { Messages = [new TextMessage { Role = TextRole.User, Content = new string('a', 30_000) }], MaxTokens = 300 };
        KnobStore.Set(EngineKnobs.TextContextTokens, 0);
        try
        {
            Assert.Equal(10_364, TextService.PlannedContextTokens(request));
            Assert.Equal(10_064 + TextService.PlannedReplyAllowance, TextService.PlannedContextTokens(request with { MaxTokens = int.MaxValue }));
            Assert.Equal(8192, TextService.PlannedContextTokens(request with { Messages = [new TextMessage { Role = TextRole.User, Content = "Hi" }] }));
            KnobStore.Set(EngineKnobs.TextContextTokens, 32768);
            Assert.Equal(32768, TextService.PlannedContextTokens(request));
            Assert.Equal(32768, TextService.PlannedContextTokens(request with { Messages = [new TextMessage { Role = TextRole.User, Content = "Hi" }] }));
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.TextContextTokens);
        }
    }

    /// <summary>Everything a load plans from the model's file: the split over two devices at a roomy and a tight budget, the planner's demand, and
    /// its decisions for one roomy and one tight card.</summary>
    private static Snapshot PlanSnapshot(string path, int context)
    {
        using GgufLoader header = new();
        header.Load(path);
        int layers = Qwen4MtpLayout.TrunkLayers(header.Metadata);
        List<string> split = [];
        foreach (long budget in (long[])[8 * Gib, 512 * Mib + 2 * Mib])
        {
            try
            {
                (IReadOnlyList<LlmStagePlan> plan, bool[] offloaded, long[] cache, long[] dense, long[] expert, long head) =
                    TextService.PlanQwen4SplitFor(header, layers, ["cuda:0", "cuda:1"], [budget, budget], context);
                split.Add(string.Join(";", plan.Select(s => $"{s.Device}[{s.StartLayer},{s.EndLayer})")) + $"|{string.Join(",", offloaded)}"
                    + $"|{string.Join(",", cache)}|{string.Join(",", dense)}|{string.Join(",", expert)}|{head}");
            }
            catch (NotSupportedException ex)
            {
                split.Add("refused: " + ex.Message);
            }
        }
        TextPlacementDemand demand = TextPlacementDemandReader.FromGguf(path, context, includeRedundantSplits: false, kvF16: false);
        List<string> decisions = [];
        foreach (long free in (long[])[24 * Gib, demand.DenseBytes + demand.KvBytesPerToken * context + (1536 + 600) * Mib])
        {
            foreach (TextPlacementMode mode in (TextPlacementMode[])[TextPlacementMode.Auto, TextPlacementMode.Offload])
            {
                TextPlacement p = TextPlacementPlanner.Plan(demand, [new TextPlacementDevice("cuda:0", free)], 64 * Gib, mode);
                decisions.Add($"{p.Mode}|{p.Feasible}|{p.ExpertBudgetBytes}|{p.RequiredBytes}|{p.Reason}");
            }
        }
        return new Snapshot(string.Join("\n", split), demand, string.Join("\n", decisions));
    }

    private sealed record Snapshot(string Split, TextPlacementDemand Demand, string Decisions);

    /// <summary>The SSM backbone loads only a Qwen3-VL tower, so a sidecar of another projector type reports no image input; the same
    /// sidecar as Qwen3-VL does.</summary>
    [Qwen4TinyFact]
    public void Capabilities_ASidecarThatIsNotQwen3Vl_ReportsNoImages()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        string mmproj = Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf");
        WriteTinyMmproj(mmproj, TinyHidden, projectorType: "qwen2vl_merger");
        Assert.False(TextService.InputCapabilities(path).Images);

        WriteTinyMmproj(mmproj, TinyHidden);
        Assert.True(TextService.InputCapabilities(path).Images);
    }

    /// <summary>A second image is refused by name: the Qwen4 image path takes one per request.</summary>
    [Fact]
    public void VisionMessages_TwoImages_AreRefusedByName()
    {
        TextRequest request = ImageRequest("cpu") with
        {
            Messages = [.. ImageRequest("cpu").Messages, new TextMessage { Role = TextRole.User, Content = "and this?", Images = [BlankImage()] }],
        };

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => TextService.Qwen4VisionMessages(request));

        Assert.Contains("one image per request", ex.Message);
    }

    /// <summary>Tools no longer refuse an image request: the conversation keeps its tool turns, and a forced tool is named in the system
    /// turn as on the text route.</summary>
    [Fact]
    public void VisionMessages_TakeToolsAndToolTurns_AndForceTheNamedTool()
    {
        ToolDefinition weather = new() { Name = "get_weather", Description = "Weather", JsonSchema = "{}" };
        TextRequest request = ImageRequest("cpu") with
        {
            SystemPrompt = "be brief",
            Tools = [weather],
            ForceToolId = "get_weather",
            Messages =
            [
                .. ImageRequest("cpu").Messages,
                new TextMessage { Role = TextRole.Assistant, Content = "", ToolCalls = [new NativeToolCall { Id = "call_1", Name = "get_weather" }] },
                new TextMessage { Role = TextRole.Tool, Content = "sunny", ToolCallId = "call_1" },
            ],
        };
        IReadOnlyList<LLM.ChatTemplates.ChatMessage> messages = TextService.Qwen4VisionMessages(request);

        Assert.Equal(["system", "user", "assistant", "tool"], messages.Select(m => m.Role));
        Assert.Contains("be brief", messages[0].Content, StringComparison.Ordinal);
        Assert.Contains("get_weather", messages[0].Content, StringComparison.Ordinal);
        Assert.Equal("call_1", Assert.Single(messages[2].ToolCalls!).Id);
        Assert.Equal("call_1", messages[3].ToolCallId);

        Assert.Throws<HartsyInference.Core.Exceptions.HartsyInferenceException>(() =>
            TextService.Qwen4VisionMessages(request with { ForceToolId = "missing" }));
    }

    /// <summary>The image becomes block 0 ahead of its turn's text, and the system prompt leads the conversation.</summary>
    [Fact]
    public void VisionMessages_PutTheImageAheadOfItsText()
    {
        TextRequest request = ImageRequest("cpu") with { SystemPrompt = "be brief" };

        IReadOnlyList<LLM.ChatTemplates.ChatMessage> messages = TextService.Qwen4VisionMessages(request);

        Assert.Equal(["system", "user"], messages.Select(m => m.Role));
        Assert.Equal("be brief", messages[0].Content);
        LLM.ChatTemplates.ContentBlock[] blocks = [.. messages[1].Blocks!];
        Assert.Equal(new LLM.ChatTemplates.ImageBlock(0), blocks[0]);
        Assert.Equal(new LLM.ChatTemplates.TextBlock("what is this?"), blocks[1]);
    }

    /// <summary>The image route reads the effort as the text route does: <c>max</c> renders xhigh and <c>low</c> renders low, an effort alone asks for
    /// thinking, an explicit thinking-off drops it, and a numeric effort is refused by name.</summary>
    [Theory]
    [InlineData(null, 100, "xhigh")]
    [InlineData(null, 50, "low")]
    [InlineData(null, 75, "high")]
    [InlineData(true, null, "high")]
    [InlineData(false, 100, "off")]
    [InlineData(null, null, "off")]
    public void ImageEffort_RendersAsTheTextRouteDoes(bool? enableThinking, int? effort, string rendered) =>
        Assert.Equal(rendered, Qwen4ConversationEncoder.EffortOf(
            LLM.ChatTemplates.ChatTemplateEncoderAdapter.Options(addGenerationPrompt: true, enableThinking, tools: null, effort)));

    /// <summary>Through the text service: an effort with no thinking switch opens the reasoning block, thinking off with an effort does not, and
    /// a numeric effort is refused by name.</summary>
    [Qwen4TinyFact]
    public async Task ImageInput_ReasoningEffort_ReachesThePrompt()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        WriteTinyMmproj(Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf"), TinyHidden);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        ConcurrentQueue<string> log = new();
        Logs.SetLogger((_, message) => log.Enqueue(message));
        try
        {
            async Task<string> Run(bool? thinking, int? effort)
            {
                log.Clear();
                await engine.Text.GenerateAsync(spec, ImageRequest("cpu") with { EnableThinking = thinking, ReasoningEffort = effort });
                return log.Last(m => m.Contains("[Qwen4VlGenerator] image grid", StringComparison.Ordinal));
            }

            Assert.Contains("reasoning open True", await Run(null, 100));
            Assert.Contains("reasoning open False", await Run(false, 100));
            // Unset switch and effort think by default, as the reference encoder does; an explicit off still wins.
            Assert.Contains("reasoning open True", await Run(null, null));
            Assert.Contains("reasoning open False", await Run(false, null));
            Exception ex = await Assert.ThrowsAnyAsync<Exception>(() => Run(null, 60));
            Assert.Contains("Qwen4 reasoning effort 60 is refused by name", ex.ToString());
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
    }

    private static TextRequest ImageRequest(string device) => new()
    {
        Messages = [new TextMessage { Role = TextRole.User, Content = "what is this?", Images = [BlankImage()] }],
        Device = device,
        Temperature = 0,
        MaxTokens = 2,
    };

    private static ImageData BlankImage()
    {
        byte[] rgb = new byte[8 * 8 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)(i * 37);
        return new ImageData { Rgb = rgb, Width = 8, Height = 8 };
    }

    /// <summary>Runs only when the tiny qwen4exp fixture is in the repository; otherwise the test reports a skip with the reason.</summary>
    private sealed class Qwen4TinyFactAttribute : FactAttribute
    {
        public Qwen4TinyFactAttribute()
        {
            if (!File.Exists(TinyGgufPath()))
                Skip = "SKIPPED: tests/HartsyInference.LLM.Tests/Fixtures/Qwen4/tiny_gguf/tiny_qwen4exp_f32.gguf is not in the repository.";
        }
    }

    /// <summary>As <see cref="Qwen4TinyFactAttribute"/>, and also skipped, never passed, without a usable CUDA device.</summary>
    private sealed class Qwen4TinyCudaFactAttribute : FactAttribute
    {
        public Qwen4TinyCudaFactAttribute()
        {
            if (!File.Exists(TinyGgufPath()))
                Skip = "SKIPPED: tests/HartsyInference.LLM.Tests/Fixtures/Qwen4/tiny_gguf/tiny_qwen4exp_f32.gguf is not in the repository.";
            else if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}).";
        }
    }

    /// <summary>The tiny F32 qwen4exp GGUF the LLM tests use. It has no tokenizer, so the test writes a copy with one (<see cref="WriteTokenizedTiny"/>).</summary>
    internal static string TinyGgufPath()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir is not null)
        {
            string candidate = Path.Combine(dir, "tests", "HartsyInference.LLM.Tests", "Fixtures", "Qwen4", "tiny_gguf", "tiny_qwen4exp_f32.gguf");
            if (File.Exists(candidate)) return candidate;
            dir = Path.GetDirectoryName(dir);
        }
        return Path.Combine(AppContext.BaseDirectory, "missing", "tiny_qwen4exp_f32.gguf");
    }

    /// <summary>Writes a copy of the tiny fixture with an embedded byte-level tokenizer: every byte is a token, "hi" merges, and the chat encoder's control ids
    /// are the real Qwen4 ones. The token embedding and lm_head are widened to <see cref="Vocab"/> rows with small deterministic values, so the chat
    /// template's ids index real rows. The reply is not checked for content, only that the path runs.</summary>
    /// <param name="withMrope">Adds <c>rope.dimension_sections</c> over the tiny trunk's two rotary pairs, which an image prompt needs.</param>
    private string WriteTokenizedTiny(bool withMrope = false) => WriteTokenizedTiny(_root, withMrope);

    /// <summary>As <see cref="WriteTokenizedTiny(bool)"/>, into <paramref name="root"/>, for other test classes.</summary>
    internal static string WriteTokenizedTiny(string root, bool withMrope = false)
    {
        Directory.CreateDirectory(root);
        string path = Path.Combine(root, "tiny_qwen4exp_tokenized_f32.gguf");
        // The raw loader, not GgufModelLoader: that one relabels every matrix's shape to [out, in], and writing the relabelled shape back would
        // break the file's own layout.
        using GgufLoader source = new();
        source.Load(TinyGgufPath());
        List<Tensor> widened = [];
        using (GgufWriter writer = new(path))
        {
            CopyMetadata(writer, source.Metadata);
            if (withMrope) writer.SetMetadata("qwen4exp.rope.dimension_sections", new[] { 1, 1, 0, 0 });
            writer.SetMetadata("tokenizer.ggml.model", "gpt2");
            writer.SetMetadata("tokenizer.ggml.tokens", Vocabulary());
            writer.SetMetadata("tokenizer.ggml.merges", new[] { "h i" });
            foreach (GgufTensorDescriptor desc in source.Descriptors.Values)
            {
                // Each tensor goes back in the header's own (ggml) order: GetTensor hands out row-major [out, in], which would swap the file's shape.
                if (desc.Name is "token_embd.weight" or "output.weight")
                {
                    Tensor wide = Widen(desc.Shape, Vocab);
                    widened.Add(wide);
                    writer.AddTensor(desc.Name, wide);
                }
                else
                {
                    writer.AddTensor(desc.Name, source.GetTensor(desc.Name).Reshape(Reversed(desc.Shape)));
                }
            }
            writer.Flush();
        }
        foreach (Tensor t in widened) t.Dispose();
        VerifyHeader(path, source);
        return path;
    }

    /// <summary>Reads the written header back and fails by tensor name when a shape or dtype differs from the source, except the two widened vocabulary tensors.</summary>
    private static void VerifyHeader(string written, GgufLoader source)
    {
        using GgufLoader check = new();
        check.Load(written);
        foreach (GgufTensorDescriptor want in source.Descriptors.Values)
        {
            GgufTensorDescriptor got = check.Descriptors[want.Name];
            bool widened = want.Name is "token_embd.weight" or "output.weight";
            if (got.DType != want.DType || (!widened && !got.Shape.Equals(want.Shape)))
                throw new InvalidOperationException($"Header round trip changed '{want.Name}': source {Dims(want.Shape)} {want.DType.Name}, written {Dims(got.Shape)} {got.DType.Name}.");
        }
    }

    private static string Dims(TensorShape shape) => string.Join("x", Enumerable.Range(0, shape.Rank).Select(i => shape[i]));

    /// <summary>The same dims in the opposite order: <see cref="GgufWriter"/> writes a tensor's shape reversed, so a header shape goes through this first.</summary>
    private static TensorShape Reversed(TensorShape shape) => new(Enumerable.Range(0, shape.Rank).Reverse().Select(i => shape[i]).ToArray());

    /// <summary>Copies the source's metadata as it is stored, so every value keeps its GGUF type. <see cref="GgufMetadata"/> keeps its values privately.</summary>
    private static void CopyMetadata(GgufWriter writer, GgufMetadata metadata)
    {
        System.Reflection.FieldInfo field = typeof(GgufMetadata).GetField("_values", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException("GgufMetadata no longer keeps its values in _values.");
        Dictionary<string, object> values = (Dictionary<string, object>)field.GetValue(metadata)!;
        foreach (KeyValuePair<string, object> kv in values) writer.SetMetadata(kv.Key, kv.Value);
    }

    /// <summary>The vocabulary: the 256 byte-level tokens, "hi" for the merge, the chat control tokens at their Qwen4 ids, and filler above them.</summary>
    private static string[] Vocabulary()
    {
        string[] tokens = new string[Vocab];
        for (int b = 0; b < 256; b++) tokens[b] = ByteLevelCodec.EncodeBytes([(byte)b]);
        tokens[256] = "hi";
        for (int i = 257; i < Vocab; i++) tokens[i] = $"<unused{i}>";
        foreach ((string token, int id) in Qwen4ChatEncoder.Specials) tokens[id] = token;
        tokens[248053] = "<|vision_start|>";
        tokens[248054] = "<|vision_end|>";
        tokens[248056] = "<|image_pad|>";
        return tokens;
    }

    /// <summary>The tiny trunk's hidden width, which the synthetic tower projects to.</summary>
    internal const int TinyHidden = 64;

    /// <summary>Writes a one-block Qwen3-VL mmproj (<c>qwen3vl_merger</c>, hidden 32, patch 16, merge 2) projecting to <paramref name="projection"/>,
    /// with small deterministic weights. Shapes are the real mmproj's in row-major order (the writer reverses them into the ggml header).</summary>
    internal static void WriteTinyMmproj(string path, int projection, string projectorType = "qwen3vl_merger")
    {
        const int H = 32, Inter = 64, Patch = 16, Merge = 2, Grid = 8;
        int mergeDim = H * Merge * Merge;
        Random rng = new(11);
        using GgufWriter writer = new(path);
        writer.SetMetadata("general.architecture", "clip");
        writer.SetMetadata("clip.projector_type", projectorType);
        writer.SetMetadata("clip.has_vision_encoder", true);
        writer.SetMetadata("clip.vision.embedding_length", (uint)H);
        writer.SetMetadata("clip.vision.block_count", 1u);
        writer.SetMetadata("clip.vision.attention.head_count", 2u);
        writer.SetMetadata("clip.vision.feed_forward_length", (uint)Inter);
        writer.SetMetadata("clip.vision.patch_size", (uint)Patch);
        writer.SetMetadata("clip.vision.image_size", (uint)(Grid * Patch));
        writer.SetMetadata("clip.vision.projection_dim", (uint)projection);
        writer.SetMetadata("clip.vision.spatial_merge_size", (uint)Merge);
        writer.SetMetadata("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        writer.SetMetadata("clip.vision.image_mean", new[] { 0.5f, 0.5f, 0.5f });
        writer.SetMetadata("clip.vision.image_std", new[] { 0.5f, 0.5f, 0.5f });
        List<Tensor> owned = [];
        void Add(string name, float scale, float offset, params long[] dims)
        {
            Tensor t = new(new TensorShape(dims), DType.F32);
            Span<float> v = t.AsSpan<float>();
            for (int i = 0; i < v.Length; i++) v[i] = offset + (float)(rng.NextDouble() * 2 - 1) * scale;
            owned.Add(t);
            writer.AddTensor(name, t);
        }
        Add("v.patch_embd.weight", 0.05f, 0, H, 3, Patch, Patch);
        Add("v.patch_embd.weight.1", 0.05f, 0, H, 3, Patch, Patch);
        Add("v.patch_embd.bias", 0.05f, 0, H);
        Add("v.position_embd.weight", 0.05f, 0, Grid * Grid, H);
        Add("v.blk.0.ln1.weight", 0.05f, 1, H);
        Add("v.blk.0.ln1.bias", 0.05f, 0, H);
        Add("v.blk.0.attn_qkv.weight", 0.1f, 0, 3 * H, H);
        Add("v.blk.0.attn_qkv.bias", 0.05f, 0, 3 * H);
        Add("v.blk.0.attn_out.weight", 0.1f, 0, H, H);
        Add("v.blk.0.attn_out.bias", 0.05f, 0, H);
        Add("v.blk.0.ln2.weight", 0.05f, 1, H);
        Add("v.blk.0.ln2.bias", 0.05f, 0, H);
        Add("v.blk.0.ffn_up.weight", 0.1f, 0, Inter, H);
        Add("v.blk.0.ffn_up.bias", 0.05f, 0, Inter);
        Add("v.blk.0.ffn_down.weight", 0.1f, 0, H, Inter);
        Add("v.blk.0.ffn_down.bias", 0.05f, 0, H);
        Add("v.post_ln.weight", 0.05f, 1, H);
        Add("v.post_ln.bias", 0.05f, 0, H);
        Add("mm.0.weight", 0.05f, 0, mergeDim, mergeDim);
        Add("mm.0.bias", 0.05f, 0, mergeDim);
        Add("mm.2.weight", 0.05f, 0, projection, mergeDim);
        Add("mm.2.bias", 0.05f, 0, projection);
        writer.Flush();
        foreach (Tensor t in owned) t.Dispose();
    }

    /// <summary>A new F32 tensor of the header shape <paramref name="headerShape"/>, with its vocabulary dimension (the largest) set to <paramref name="vocab"/> rows and small values.</summary>
    private static Tensor Widen(TensorShape headerShape, long vocab)
    {
        long[] dims = [.. Enumerable.Range(0, headerShape.Rank).Select(i => headerShape[i])];
        dims[Array.IndexOf(dims, dims.Max())] = vocab;
        Tensor wide = new(Reversed(new TensorShape(dims)), DType.F32);
        Span<float> values = wide.AsSpan<float>();
        Random rng = new(7);
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 0.04 - 0.02);
        return wide;
    }

    /// <summary>A draft (MTP) block bundled after the trunk is neither counted in the layer total nor charged as dense or expert bytes.</summary>
    [Fact]
    public void Demand_ExcludesTheDraftBlockFromLayersAndBytes()
    {
        long? Keys(string key) => key switch
        {
            "block_count" => 41,
            "nextn_predict_layers" => 1,
            "attention.head_count" => 8,
            "embedding_length" => 256,
            "hyper_connection.count" => 4,
            _ => null,
        };
        TextTensorInfo[] trunk = [new("blk.39.ffn_gate_exps.weight", DType.Q4_K, 8 * 64 * 256), new("blk.39.attn_q.weight", DType.F32, 256 * 256)];
        TextTensorInfo[] draft = [new("blk.40.ffn_gate_exps.weight", DType.Q4_K, 8 * 64 * 256), new("blk.40.attn_q.weight", DType.F32, 256 * 256),
            new("blk.40.nextn.eh_proj.weight", DType.F32, 512 * 256)];

        TextPlacementDemand without = TextPlacementDemandReader.FromHeader(trunk, Keys, 1024, false, false);
        TextPlacementDemand with = TextPlacementDemandReader.FromHeader([.. trunk, .. draft], Keys, 1024, false, false);

        Assert.Equal(40, with.LayerCount);
        Assert.Equal(without.DenseBytes, with.DenseBytes);
        Assert.Equal(without.ExpertBytes, with.ExpertBytes);
    }
}
