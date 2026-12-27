using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class DitStageProfileTests
{
    private const long GiB = 1L << 30;

    [Fact]
    public void RawCutsAreIndependentOfPendingClaimsAndTotalsCanHideAnOverflow()
    {
        DitStageProfile profile = new(GiB, [2 * GiB, 2 * GiB, 3 * GiB, GiB]);
        DitStageDevice first = new("cuda:0", 9 * GiB, 7 * GiB);
        DitStageDevice second = new("cuda:1", 8 * GiB, 3 * GiB);
        DitStagePlan plan = profile.Plan([first, second]);
        Assert.Equal(new DitStageRange("cuda:0", 0, 2, 5 * GiB), plan.Stages[0]);
        Assert.Equal(new DitStageRange("cuda:1", 2, 4, 4 * GiB), plan.Stages[1]);
        Assert.False(plan.Fits);
        Assert.Contains("cuda:1", plan.Failure);
        Assert.Null(plan.Unknown);
        Assert.True(plan.Devices.Sum(d => d.WeightBytes) < plan.Devices.Sum(d => d.AvailableBytes));
        DitStagePlan room = profile.Plan([first, second with { AvailableBytes = 5 * GiB }]);
        Assert.Equal(plan.Stages.ToArray(), room.Stages.ToArray());
        Assert.Null(room.Failure);
        Assert.NotNull(room.Unknown);
        Assert.False(room.Fits);
    }

    [Fact]
    public void RepeatedPhysicalStagesDivideTheRawReadingButShareOneBudget()
    {
        DitStageProfile profile = new(0, Enumerable.Repeat(GiB, 6).ToArray());
        DitStageDevice first = new("cuda:2", 20 * GiB, 5 * GiB);
        DitStageDevice second = new("cuda:3", 10 * GiB, 8 * GiB);
        DitStagePlan plan = profile.Plan([first, second, first], activationBytes: GiB);
        Assert.True(plan.Fits);
        Assert.Equal([2, 4, 6], plan.Stages.Select(range => range.EndBlock).ToArray());
        Assert.Equal(2, plan.Devices.Count);
        Assert.Equal(new DitStageBudget("cuda:2", 4 * GiB, 5 * GiB, 5 * GiB), plan.Devices[0]);
        first = first with { AvailableBytes = 5 * GiB - 1 };
        DitStagePlan pressure = profile.Plan([first, second, first], GiB);
        Assert.Contains("cuda:2", pressure.Failure);
        Assert.Contains("1 B", pressure.Failure);
    }

    [Fact]
    public void UnknownReadingsAreDistinctFromZeroAndCannotConfirmAFit()
    {
        DitStageProfile profile = new(0, [1, 2]);
        DitStageDevice first = new("cuda:0", 4 * GiB, 2 * GiB);
        DitStageDevice second = new("cuda:1", 4 * GiB, null);
        Assert.NotNull(profile.Plan([first, second], 0).Unknown);
        Assert.NotNull(profile.Plan([first, second with { RawFreeBytes = null }], 0).Unknown);
        Assert.NotNull(profile.Plan([first, second with { RawFreeBytes = 0, AvailableBytes = 0 }], 0).Failure);
        Assert.NotNull(profile.Plan([first, second, first], 0).Unknown);
        Assert.Throws<OverflowException>(() => profile.Plan([first, second], long.MaxValue));
    }

    [Theory]
    [InlineData("")]
    [InlineData("transformer.")]
    public void HeaderMatchesActualQwenTransformerAfterNormConversions(string prefix)
    {
        Dictionary<string, SafeTensorDescriptor> descriptors = Fixture(prefix);
        DitStageProfile profile = Assert.IsType<DitStageProfile>(DitStageProfile.Read("qwen-image", Header(descriptors)));
        Dictionary<string, Tensor> source = descriptors.ToDictionary(pair => pair.Key,
            pair => new Tensor(pair.Value.Shape, pair.Value.DType));
        using QwenImageTransformer transformer = new(QwenImageConfig.V1);
        try
        {
            // Production binding on lazy tensors. Only the small norms need host data.
            transformer.LoadWeights(QwenImageCheckpointConverter.Convert(source).Transformer);
            Assert.Equal(transformer.BlockCount, profile.BlockCount);
            long shared = DitShardPlanner.SumWeightBytes(transformer.EnumerateSharedWeights());
            Assert.Equal(shared, profile.SharedBytes);
            long[] free = [18 * GiB, 14 * GiB, 25 * GiB];
            DitStagePlan plan = profile.Plan(free.Select((bytes, i) => new DitStageDevice($"cuda:{i}", bytes, bytes)).ToArray());
            IReadOnlyList<int> expected = PlacementPlanner.DitSplitPlan(free, transformer.BlockCount, shared);
            int start = 0;
            for (int stage = 0; stage < expected.Count; stage++)
            {
                int end = start + expected[stage];
                long blocks = DitShardPlanner.SumWeightBytes(transformer.EnumerateBlockRangeWeights(start, end));
                Assert.Equal(new DitStageRange($"cuda:{stage}", start, end, blocks + (stage == 0 ? shared : 0)), plan.Stages[stage]);
                start = end;
            }
            Assert.Equal(transformer.BlockCount, start);
            CheckBinding(transformer, plan);
            Assert.True(plan.Devices.Sum(d => d.WeightBytes) > descriptors.Values.Sum(d => d.ByteLength));
        }
        finally
        {
            foreach (Tensor weight in transformer.EnumerateWeights()) weight.Dispose();
            foreach (Tensor tensor in source.Values) tensor.Dispose();
        }
    }

    private static void CheckBinding(QwenImageTransformer transformer, DitStagePlan plan)
    {
        using IBackend a = IdentityOnly.CreateDevice("cuda:0");
        using IBackend b = IdentityOnly.CreateDevice("cuda:1");
        using IBackend c = IdentityOnly.CreateDevice("cuda:2");
        RecipeContext context = new()
        {
            CheckpointPath = "fixture", Backend = a, DitShardBackends = [b, c], DitPlan = plan,
        };
        List<DitShardStage> actual = Assert.IsType<List<DitShardStage>>(QwenImageRecipe.BindDitPlan(context, transformer));
        Assert.Equal(plan.Stages.Count, actual.Count);
        for (int i = 0; i < actual.Count; i++)
        {
            Assert.Equal(plan.Stages[i].Device, actual[i].Backend.DeviceKey);
            Assert.Equal(plan.Stages[i].StartBlock, actual[i].StartBlock);
            Assert.Equal(plan.Stages[i].EndBlock, actual[i].EndBlock);
        }
        Assert.Null(QwenImageRecipe.BindDitPlan(context with { DitPlan = null }, transformer));
        void Reject(RecipeContext bad) =>
            Assert.Throws<InvalidOperationException>(() => QwenImageRecipe.BindDitPlan(bad, transformer));
        Reject(context with { DitShardBackends = [c] });
        Reject(context with { DitShardBackends = [c, b] });
        Reject(context with { DitPlan = plan with { Devices = [] } });
        DitStageRange[] ranges = plan.Stages.ToArray();
        ranges[1] = plan.Stages[1] with { StartBlock = plan.Stages[1].StartBlock - 1 };
        Reject(context with { DitPlan = plan with { Stages = ranges } });
        ranges[1] = plan.Stages[1] with { WeightBytes = plan.Stages[1].WeightBytes + 1 };
        Reject(context with { DitPlan = plan with { Stages = ranges } });
    }

    /// <summary>Binding must never ask for a new free-byte reading to recalculate the admitted cut.</summary>
    public class IdentityOnly : DispatchProxy
    {
        private string _key = "";

        internal static IBackend CreateDevice(string key)
        {
            IBackend proxy = Create<IBackend, IdentityOnly>();
            ((IdentityOnly)proxy)._key = key;
            return proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => targetMethod?.Name switch
        {
            "get_DeviceKey" => _key,
            "Dispose" => null,
            _ => throw new NotSupportedException(targetMethod?.Name),
        };
    }

    [Fact]
    public void UnsupportedLayoutsDoNotBorrowTheV1Projection()
    {
        Dictionary<string, SafeTensorDescriptor> descriptors = Fixture("");
        CheckpointHeader header = Header(descriptors);
        Assert.Null(DitStageProfile.Read("qwen-image-2.1", header));
        Assert.Null(DitStageProfile.Read("qwen-image", header with { Format = ModelFormat.Gguf }));
        descriptors.Add("time_text_embed.addition_t_embedding.weight", descriptors["img_in.weight"]);
        Assert.Null(DitStageProfile.Read("qwen-image", header));
        descriptors.Remove("time_text_embed.addition_t_embedding.weight");
        descriptors.Remove("transformer_blocks.59.attn.to_q.weight");
        Assert.Null(DitStageProfile.Read("qwen-image", header));
    }

    private static CheckpointHeader Header(Dictionary<string, SafeTensorDescriptor> descriptors) =>
        new(ModelFormat.SafeTensors, descriptors, new Dictionary<string, string>());

    private static Dictionary<string, SafeTensorDescriptor> Fixture(string prefix)
    {
        Dictionary<string, SafeTensorDescriptor> result = new(StringComparer.Ordinal);
        QwenImageConfig config = QwenImageConfig.V1;
        int hidden = config.HiddenSize;
        int patch = config.InChannels * config.PatchSize * config.PatchSize;
        long offset = 0;

        void Add(string key, TensorShape shape, DType dtype)
        {
            long bytes = Tensor.ComputeByteSize(shape, dtype);
            result.Add(prefix + key, new SafeTensorDescriptor
            {
                Name = prefix + key, DType = dtype, Shape = shape, DataOffset = offset, ByteLength = bytes,
            });
            offset += bytes;
        }

        void Linear(string key, int output, int input)
        {
            Add(key + ".weight", new TensorShape(output, input), DType.BF16);
            Add(key + ".bias", new TensorShape(output), DType.F32);
        }

        Add("txt_norm.weight", new TensorShape(config.ContextDim), DType.F16);
        Linear("txt_in", hidden, config.ContextDim);
        Linear("img_in", hidden, patch);
        Linear("time_text_embed.timestep_embedder.linear_1", hidden, 256);
        Linear("time_text_embed.timestep_embedder.linear_2", hidden, hidden);
        Linear("norm_out.linear", hidden * 2, hidden);
        Linear("proj_out", patch, hidden);
        for (int i = 0; i < config.Depth; i++)
        {
            string block = $"transformer_blocks.{i}.";
            foreach (string branch in new[] { "img", "txt" })
            {
                Linear(block + branch + "_mod.1", hidden * 6, hidden);
                Linear(block + branch + "_mlp.net.0.proj", hidden * 4, hidden);
                Linear(block + branch + "_mlp.net.2", hidden, hidden * 4);
            }
            foreach (string name in new[] { "to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out" })
                Linear(block + "attn." + name, hidden, hidden);
            foreach (string name in new[] { "norm_q", "norm_k", "norm_added_q", "norm_added_k" })
                Add(block + "attn." + name + ".weight", new TensorShape(config.HeadDim), DType.F16);
        }
        return result;
    }
}
