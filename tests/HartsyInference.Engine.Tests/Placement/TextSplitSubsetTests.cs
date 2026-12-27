using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>All byte counts and device snapshots are synthetic. No backend is opened.</summary>
public sealed class TextSplitSubsetTests
{
    private const long GiB = 1L << 30;
    private const long MiB = 1L << 20;
    private const long Reserve = TextPlacementPlanner.ReserveBytes;

    [Theory]
    [InlineData(false, 96L)]
    [InlineData(true, 80L)]
    public void HeaderMapsEmbeddingNormToFirstStageAndTiedOrSeparateHeadToLast(bool separate, long headBytes)
    {
        TextPlacementDemand demand = ReadHeader(separate, [0, 1]);
        Assert.False(demand.MissingLayerMap);
        // Each stage has a 4x4 F16 projection and an F32 norm. Only stage zero has the embedding norm pair.
        Assert.Equal(new long[] { 80, 48 }, demand.LayerBytes);
        Assert.Equal(headBytes, demand.HeadBytes);
        TextPlacement plan = TextPlacementPlanner.Plan(demand with { KvBytesPerToken = 0, PrefillBytesPerToken = 0 },
            [new("cuda:0", Reserve + 80), new("cuda:1", Reserve + 48 + headBytes)], null, TextPlacementMode.Split);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal(Reserve + 80, plan.DeviceBudgets![0].RequiredBytes);
        Assert.Equal(Reserve + 48 + headBytes, plan.DeviceBudgets[1].RequiredBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MissingFirstBlockOrUnexpectedBlockCannotBeHiddenByEmbeddingNorm(bool unexpected)
    {
        TextPlacementDemand demand = ReadHeader(false, unexpected ? [0, 1, 2] : [1]);
        Assert.True(demand.MissingLayerMap);
        Assert.Null(demand.LayerBytes);
        TextPlacementDevice[] devices = Devices(2, 4);
        TextPlacement split = TextPlacementPlanner.Plan(demand, devices, null, TextPlacementMode.Split);
        Assert.False(split.Feasible);
        Assert.Contains("layer map", split.Reason);
        // A missing split profile must not prevent Auto from evaluating another permitted execution path.
        TextPlacement auto = TextPlacementPlanner.Plan(demand with { ExpertBytes = 4 * GiB },
            devices, 8 * GiB, TextPlacementMode.Auto);
        Assert.True(auto.Feasible, auto.Reason);
        Assert.Equal(TextPlacementMode.Offload, auto.Mode);
    }

    [Fact]
    public void HalfPrecisionMoeGatesUseF32BytesOnTheStageThatOwnsThem()
    {
        TextPlacementDemand plain = ReadHeader(false, [0, 1]);
        TextPlacementDemand routed = ReadHeader(false, [0, 1], routers: true);
        const int added = (2 * 4 + 4) * sizeof(float);
        Assert.Equal(new long[] { 80, 48 + added }, routed.LayerBytes);
        Assert.Equal(plain.DenseBytes + added, routed.DenseBytes);
        Assert.Equal(plain.ExpertBytes, routed.ExpertBytes);
    }

    [Fact]
    public void AbsolutePositionRowsStayOnHost()
    {
        TextPlacementDemand demand = ReadHeader(false, [0, 1], positions: true);
        Assert.Equal(new long[] { 48, 48 }, demand.LayerBytes);
        Assert.Equal(96L, demand.HeadBytes);
    }

    [Fact]
    public void DuplicateStageCannotDoubleTheFreeDeviceBudget()
    {
        TextPlacementDemand demand = new(4 * GiB, 0, 2, 0, 1) { LayerBytes = [2 * GiB, 2 * GiB] };
        TextPlacementDevice gpu = new("cuda:0", Reserve + 2 * GiB);
        TextPlacement plan = TextPlacementPlanner.Plan(demand, [gpu, gpu], null, TextPlacementMode.Split);
        Assert.False(plan.Feasible);
        Assert.Contains("distinct GPUs", plan.Reason);
    }

    private static TextPlacementDemand ReadHeader(bool separate, int[] blocks, bool positions = false, bool routers = false)
    {
        string path = Path.Combine(Path.GetTempPath(), $"hartsy-stage-{Guid.NewGuid():N}.gguf");
        try
        {
            using (GgufWriter writer = new(path))
            {
                string architecture = positions ? "gpt2" : "bloom";
                writer.SetMetadata("general.architecture", architecture);
                writer.SetMetadata($"{architecture}.block_count", 2u);
                writer.SetMetadata($"{architecture}.embedding_length", 4u);
                writer.SetMetadata($"{architecture}.attention.head_count", 1u);
                void Add(string name, TensorShape shape) =>
                    writer.AddTensor(name, shape, DType.F16, () => new Tensor(shape, DType.F16));
                Add("token_embd.weight", new TensorShape(8, 4));
                if (positions) Add("position_embd.weight", new TensorShape(16, 4));
                else
                {
                    Add("token_embd_norm.weight", new TensorShape(4));
                    Add("token_embd_norm.bias", new TensorShape(4));
                }
                foreach (int layer in blocks)
                {
                    Add($"blk.{layer}.attn_q.weight", new TensorShape(4, 4));
                    Add($"blk.{layer}.attn_norm.weight", new TensorShape(4));
                }
                if (routers)
                {
                    Add("blk.1.ffn_gate_inp.weight", new TensorShape(2, 4));
                    Add("blk.1.ffn_gate_inp_shexp.weight", new TensorShape(1, 4));
                }
                Add("output_norm.weight", new TensorShape(4));
                Add("output_norm.bias", new TensorShape(4));
                if (separate) Add("output.weight", new TensorShape(6, 4));
                writer.Flush();
            }
            return TextPlacementDemandReader.FromGguf(path, 1, includeRedundantSplits: true, kvF16: true);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void BypassesBusyGpuAndAccountsForEveryLiveStageAllocation()
    {
        TextPlacementDemand demand = new(7 * GiB, 0, 3, 3 * MiB, 2, 8 * MiB)
        {
            LayerBytes = [2 * GiB, 3 * GiB, GiB],
            HeadBytes = GiB,
            KvFixedBytes = 2 * MiB,
        };
        const long first = Reserve + 5 * GiB + 22 * MiB; // two KV rows per layer, full prefill and fixed state
        const long last = Reserve + 2 * GiB + 20 * MiB;
        TextPlacementDevice[] devices = [new("cuda:0", first), new("cuda:1", 0), new("cuda:2", last)];
        TextPlacement plan = TextPlacementPlanner.Plan(demand, devices, null, TextPlacementMode.Auto);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal(TextPlacementMode.Split, plan.Mode);
        Assert.Equal("cuda:0+cuda:2", plan.DeviceKey);
        Assert.Equal(new[] { new LlmStagePlan("cuda:0", 0, 2), new LlmStagePlan("cuda:2", 2, 3) }, plan.Stages);
        Assert.Equal(new[]
        {
            new TextDeviceBudget("cuda:0", first, first, Reserve),
            new TextDeviceBudget("cuda:2", last, last, Reserve),
        }, plan.DeviceBudgets);
    }

    [Fact]
    public void LargestSecondaryMayNeedToHostTheHead()
    {
        TextPlacementDemand demand = new(13 * GiB, 0, 3, 0, 1)
        {
            LayerBytes = [4 * GiB, 2 * GiB, 4 * GiB],
            HeadBytes = 3 * GiB,
        };
        TextPlacementDevice[] devices = Devices(4, 7, 2);
        TextPlacement plan = TextPlacementPlanner.Plan(demand, devices, null, TextPlacementMode.Split);
        Assert.True(plan.Feasible, plan.Reason);
        Assert.Equal("cuda:0+cuda:2+cuda:1", plan.DeviceKey);
        Assert.Equal(7 * GiB + Reserve, plan.DeviceBudgets![2].RequiredBytes);
        Assert.Equal(new LlmStagePlan("cuda:1", 2, 3), plan.Stages![2]);
        TextPlacement pinned = TextPlacementPlanner.Plan(demand with { RequireAllDevices = true }, devices, null, TextPlacementMode.Split);
        Assert.False(pinned.Feasible);
        Assert.Equal("cuda:0+cuda:1+cuda:2", pinned.DeviceKey);
        Assert.Contains("cuda:2", pinned.Reason);
        Assert.Contains("Free 5.00 GiB", pinned.Reason);
    }

    [Fact]
    public void ExplicitRatiosDoNotPermitSkippingTheBusyDevice()
    {
        TextPlacementDemand demand = new(8 * GiB, 0, 4, 0, 1)
        {
            LayerBytes = [2 * GiB, 2 * GiB, 2 * GiB, 2 * GiB],
            Ratios = [1, 2, 1],
        };
        TextPlacementDevice[] devices = Devices(4, 2, 4);
        TextPlacement pinned = TextPlacementPlanner.Plan(demand, devices, null, TextPlacementMode.Auto);
        Assert.False(pinned.Feasible);
        Assert.Equal(3, pinned.Devices.Count);
        Assert.Equal(new LlmStagePlan("cuda:1", 1, 3), pinned.Stages![1]);
        Assert.Equal(4 * GiB + Reserve, pinned.DeviceBudgets![1].RequiredBytes);
        Assert.Equal(2 * GiB + Reserve, pinned.DeviceBudgets[1].AvailableBytes);
        TextPlacement auto = TextPlacementPlanner.Plan(demand with { Ratios = null }, devices, null, TextPlacementMode.Auto);
        Assert.True(auto.Feasible, auto.Reason);
        Assert.Equal("cuda:0+cuda:2", auto.DeviceKey);
    }

    [Fact]
    public void FewerLayersThanVisibleGpusCanStillSplitDeterministically()
    {
        TextPlacementDemand demand = new(4 * GiB, 0, 2, 0, 1) { LayerBytes = [2 * GiB, 2 * GiB] };
        TextPlacementDevice[] devices = Devices(2, 0, 2, 2);
        TextPlacement first = TextPlacementPlanner.Plan(demand, devices, null, TextPlacementMode.Auto);
        TextPlacement next = TextPlacementPlanner.Plan(demand, devices, null, TextPlacementMode.Auto);
        Assert.True(first.Feasible, first.Reason);
        Assert.Equal("cuda:0+cuda:2", first.DeviceKey);
        Assert.Equal(first.Stages!.ToArray(), next.Stages!.ToArray());
        Assert.Equal(first.DeviceBudgets!.ToArray(), next.DeviceBudgets!.ToArray());
        TextPlacement single = TextPlacementPlanner.Plan(demand, Devices(4, 5, 7), null, TextPlacementMode.Auto);
        Assert.Equal("cuda:0", single.DeviceKey);
        Assert.Equal(4 * GiB + Reserve, Assert.Single(single.DeviceBudgets!).RequiredBytes);
    }

    [Fact]
    public void ChosenStageCountMatchesExhaustiveOrderedSubsets()
    {
        Random random = new(18);
        for (int trial = 0; trial < 96; trial++)
        {
            long[] layers = [.. Enumerable.Range(0, 6).Select(_ => random.Next(1, 9) * MiB)];
            long head = random.Next(0, 6) * MiB;
            TextPlacementDevice[] devices = [.. Enumerable.Range(0, 5)
                .Select(i => new TextPlacementDevice($"cuda:{i}", Reserve + random.Next(0, 14) * MiB))];
            TextPlacementDemand demand = new(layers.Sum() + head, 0, layers.Length, 0, 1)
            {
                LayerBytes = layers,
                HeadBytes = head,
            };
            int minimum = int.MaxValue;
            for (int last = 1; last < devices.Length; last++)
            {
                for (int mask = 0; mask < 1 << (devices.Length - 1); mask++)
                {
                    if ((mask & (1 << (last - 1))) != 0) continue;
                    TextPlacementDevice[] subset = [devices[0], .. devices.Skip(1)
                        .Where((_, index) => (mask & (1 << index)) != 0), devices[last]];
                    SplitPlan split = ByteWeightedSplitPlanner.Plan(subset.Select(static d => d.Device).ToArray(),
                        subset.Select(static d => d.FreeBytes).ToArray(), layers, head, Reserve);
                    if (split.Feasible) minimum = Math.Min(minimum, subset.Length);
                }
            }
            TextPlacement actual = TextPlacementPlanner.Plan(demand, devices, null, TextPlacementMode.Split);
            Assert.Equal(minimum != int.MaxValue, actual.Feasible);
            if (actual.Feasible) Assert.Equal(minimum, actual.Devices.Count);
        }
    }

    private static TextPlacementDevice[] Devices(params int[] usableGiB) =>
        [.. usableGiB.Select((size, i) => new TextPlacementDevice($"cuda:{i}", Reserve + size * GiB))];
}
