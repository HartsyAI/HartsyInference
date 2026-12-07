using System.Reflection;
using System.Runtime.ExceptionServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A layer-split Qwen4 trunk with each stage on its own backend must match the single-stage trunk and the transformers fixtures
/// within 1e-3, route every layer to the stage that holds it, and refuse what the stage cannot hold. Stages are CPU backends or
/// <see cref="StageGuard"/> stand-ins, so the stage plumbing runs on the CPU lane; the two-GPU twin is in <see cref="Qwen4ShardedCudaTests"/>.</summary>
public sealed class Qwen4ShardedTrunkTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");
    private static readonly string Tiny = Path.Combine(Root, "tiny");
    private static readonly string TinyModel = Path.Combine(Tiny, "model");
    private static readonly Qwen4LoadOptions Resident = new() { ResidentWeights = true };

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void TwoStages_MatchSingleStage_Logits(string fixture)
    {
        string dir = Path.Combine(Root, fixture);
        string model = Path.Combine(dir, "model");
        int[] ids = Qwen4EngineParityTests.ReadIds(dir);
        int layers = Layers(model);
        int split = layers / 2;
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        using Qwen4Model single = Qwen4Model.Load(model, first);
        using Qwen4Model sharded = Qwen4Model.Load(model, Split(first, second, split, layers), Resident);
        float[] logits = sharded.Logits(ids);
        Qwen4EngineParityTests.AssertClose($"{fixture} sharded logits", Qwen4EngineParityTests.ReadExpected(dir, "logits"), logits);
        Qwen4EngineParityTests.AssertClose($"{fixture} sharded vs single-stage logits", single.Logits(ids), logits);
    }

    [Fact]
    public void EveryLayer_RunsOnItsOwnStage()
    {
        int layers = Layers(TinyModel);
        int split = layers / 2;
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend cpu0 = new CpuBackend();
        using IBackend cpu1 = new CpuBackend();
        IBackend first = StageGuard.Create(cpu0, StageWeights(loaded, 0, split, last: false));
        IBackend second = StageGuard.Create(cpu1, StageWeights(loaded, split, layers, last: true));
        using Qwen4Model sharded = Qwen4Model.FromWeights(Split(first, second, split, layers), loaded, Resident);
        float[] logits = sharded.Logits(Qwen4EngineParityTests.ReadIds(Tiny));
        Qwen4EngineParityTests.AssertClose("guarded sharded logits", Qwen4EngineParityTests.ReadExpected(Tiny, "logits"), logits);
        for (int i = 0; i < layers; i++)
        {
            Assert.Same(i < split ? first : second, sharded.LayerBackend(i));
        }
    }

    [Fact]
    public void Routing_RefusesALayerOnTheWrongStage()
    {
        // The first stage is handed the second stage's weights, so its first layer's Linear must fail the guard.
        int layers = Layers(TinyModel);
        int split = layers / 2;
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend cpu0 = new CpuBackend();
        using IBackend cpu1 = new CpuBackend();
        IBackend wrongFirst = StageGuard.Create(cpu0, StageWeights(loaded, split, layers, last: false));
        IBackend second = StageGuard.Create(cpu1, StageWeights(loaded, split, layers, last: true));
        using Qwen4Model model = Qwen4Model.FromWeights(Split(wrongFirst, second, split, layers), loaded, Resident);
        Assert.Throws<InvalidOperationException>(() => model.Logits(Qwen4EngineParityTests.ReadIds(Tiny)));
    }

    [Fact]
    public void Placement_RefusesAPlacementThatDoesNotCoverTheLayers()
    {
        using IBackend cpu = new CpuBackend();
        ArgumentException ex = Assert.Throws<ArgumentException>(() => Qwen4Model.Load(TinyModel, new LlmPlacement([new LlmStage(cpu, 0, 2)]), Resident));
        Assert.Contains("covers 2 layers", ex.Message);
    }

    [Fact]
    public void Placement_RefusesANonQwen4BackendInAnyStageBeforeLoading()
    {
        using IBackend cpu = new CpuBackend();
        IBackend other = DispatchProxy.Create<IBackend, Qwen4EngineParityTests.NonCpuBackendStub>();
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            Qwen4Model.Load(TinyModel, new LlmPlacement([new LlmStage(cpu, 0, 2), new LlmStage(other, 2, 4)]), Resident));
        Assert.Contains("CPU and CUDA backends only", ex.Message);
    }

    [Fact]
    public void Split_RefusesToLoadWithoutResidentWeights()
    {
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            Qwen4Model.Load(TinyModel, Split(first, second, 2, 4), new Qwen4LoadOptions()));
        Assert.Contains("needs ResidentWeights", ex.Message);
    }

    [Fact]
    public void Placement_RefusesAStageThatExceedsItsDeviceBudget()
    {
        // The second stage reports 1 GiB free of 12 GiB: its headroom leaves no budget, so the load is refused before any upload.
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend cpu = new CpuBackend();
        using IBackend target = new CpuBackend();
        IBackend small = StageGuard.Create(target, StageWeights(loaded, 2, 4, last: true), DeviceKind.Cuda(1),
            new DeviceMemoryUsage(1L << 30, 12L << 30, -1, -1, -1, -1));
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            Qwen4Model.FromWeights(new LlmPlacement([new LlmStage(cpu, 0, 2), new LlmStage(small, 2, 4)]), loaded, Resident));
        Assert.Contains("layers [2,4) and lm_head", ex.Message);
        Assert.Contains("budget is 0 MB", ex.Message);
        foreach (IDisposable d in loaded.Owned) d.Dispose();
    }

    [Fact]
    public void Placement_RefusesPackedMatricesOnACpuStageByItsLayers()
    {
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        Qwen4PackedQ8Tests.PackMatrices(loaded);
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            Qwen4Model.FromWeights(Split(first, second, 2, 4), loaded, Resident));
        Assert.Contains("CPU backend (layers [0,2))", ex.Message);
        Assert.Contains("packed quantized weight", ex.Message);
        foreach (IDisposable d in loaded.Owned) d.Dispose();
    }

    [Fact]
    public void RequireF32ForCpu_RefusesPackedLmHeadOnTheLastCpuStage()
    {
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        Qwen4PackedQ8Tests.PackMatrices(loaded, key => key == "lm_head.weight");
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            Qwen4Model.FromWeights(Split(first, second, 2, 4), loaded, new Qwen4LoadOptions()));
        Assert.Contains("'lm_head.weight'", ex.Message);
        Assert.Contains("layers [2,4)", ex.Message);
        foreach (IDisposable d in loaded.Owned) d.Dispose();
    }

    [Fact]
    public void RequireF32ForCpu_AcceptsPackedMatricesOnADeviceStage()
    {
        // Packed layers 2 and 3 belong to a stage whose device is not a CPU, so the CPU stage holds only F32 matrices and the load is accepted.
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        Qwen4PackedQ8Tests.PackMatrices(loaded, key => key.Contains("layers.2.", StringComparison.Ordinal) || key.Contains("layers.3.", StringComparison.Ordinal));
        using IBackend cpu = new CpuBackend();
        using IBackend target = new CpuBackend();
        IBackend device = StageGuard.Create(target, [], DeviceKind.Cuda(0));
        using Qwen4Model model = Qwen4Model.FromWeights(new LlmPlacement([new LlmStage(cpu, 0, 2), new LlmStage(device, 2, 4)]), loaded, new Qwen4LoadOptions());
        Assert.Same(device, model.LayerBackend(3));
    }

    [Fact]
    public void Dispose_FreesResidentDeviceWeights()
    {
        int layers = Layers(TinyModel);
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend target = new CpuBackend();
        IBackend device = StageGuard.Create(target, loaded.Matrices, DeviceKind.Cuda(0),
            new DeviceMemoryUsage(8L << 30, 16L << 30, -1, -1, -1, -1));
        StageGuard guard = (StageGuard)(object)device;
        Tensor lmHead = loaded.Matrices["lm_head.weight"];
        Tensor layerWeight = loaded.Matrices.First(kv => kv.Key.Contains("layers.0.", StringComparison.Ordinal)).Value;
        Qwen4Model model = Qwen4Model.FromWeights(new LlmPlacement([new LlmStage(device, 0, layers)]), loaded,
            new Qwen4LoadOptions { ResidentWeights = true });
        model.Dispose();
        Assert.Contains(lmHead, guard.FreedWeights);
        Assert.Contains(layerWeight, guard.FreedWeights);
    }

    [Fact]
    public void LazyResident_GroupsEachLayersExpertsOnFirstUse()
    {
        int layers = Layers(TinyModel);
        int experts = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(TinyModel, "config.json"))).NumExperts;
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend target = new CpuBackend();
        IBackend device = StageGuard.Create(target, loaded.Matrices, DeviceKind.Cuda(0),
            new DeviceMemoryUsage(8L << 30, 16L << 30, -1, -1, -1, -1));
        StageGuard guard = (StageGuard)(object)device;
        using Qwen4Model model = Qwen4Model.FromWeights(new LlmPlacement([new LlmStage(device, 0, layers)]), loaded,
            new Qwen4LoadOptions { ResidentWeights = true });
        model.Logits(Qwen4EngineParityTests.ReadIds(Tiny));
        model.Logits(Qwen4EngineParityTests.ReadIds(Tiny));
        Assert.Equal(layers * 3, guard.PreloadedGroups.Count);
        Assert.All(guard.PreloadedGroups, group => Assert.Equal(experts, group.Count));
    }

    [Fact]
    public void RequireF32ForCpu_ReportsPackedLmHeadUnderTheLastStageOnly()
    {
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        Qwen4PackedQ8Tests.PackMatrices(loaded, key => key == "lm_head.weight");
        using IBackend cpu = new CpuBackend();
        using IBackend target = new CpuBackend();
        IBackend device = StageGuard.Create(target, StageWeights(loaded, 1, 3, last: false), DeviceKind.Cuda(0));
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            Qwen4Model.FromWeights(new LlmPlacement([new LlmStage(cpu, 0, 1), new LlmStage(device, 1, 3), new LlmStage(cpu, 3, 4)]), loaded,
                new Qwen4LoadOptions()));
        Assert.Contains("'lm_head.weight'", ex.Message);
        Assert.Contains("layers [3,4)", ex.Message);
        foreach (IDisposable d in loaded.Owned) d.Dispose();
    }

    private static int Layers(string model) => Qwen4Config.FromJson(File.ReadAllText(Path.Combine(model, "config.json"))).NumLayers;

    private static LlmPlacement Split(IBackend first, IBackend second, int split, int layers) =>
        new([new LlmStage(first, 0, split), new LlmStage(second, split, layers)]);

    /// <summary>The matrices of decoder layers [<paramref name="start"/>, <paramref name="end"/>), plus lm_head when <paramref name="last"/>.</summary>
    private static IEnumerable<KeyValuePair<string, Tensor>> StageWeights(Qwen4Weights loaded, int start, int end, bool last) =>
        loaded.Matrices.Where(kv => kv.Key == "lm_head.weight"
            ? last
            : Enumerable.Range(start, end - start).Any(i => kv.Key.StartsWith($"model.language_model.layers.{i}.", StringComparison.Ordinal)));

    /// <summary>A backend stand-in that forwards every call to a CPU backend. It fails a Linear whose weight the stage does not hold, and it can
    /// report a device kind and memory so the device paths run on the CPU lane.</summary>
    public class StageGuard : DispatchProxy
    {
        private IBackend _target = null!;
        private HashSet<Tensor> _allowed = null!;
        private DeviceKind? _device;
        private DeviceMemoryUsage? _memory;

        public List<Tensor> FreedWeights { get; } = [];
        public List<IReadOnlyList<Tensor>> PreloadedGroups { get; } = [];

        public static IBackend Create(IBackend target, IEnumerable<KeyValuePair<string, Tensor>> allowed, DeviceKind? device = null,
            DeviceMemoryUsage? memory = null)
        {
            IBackend proxy = DispatchProxy.Create<IBackend, StageGuard>();
            StageGuard guard = (StageGuard)(object)proxy;
            guard._target = target;
            guard._allowed = new HashSet<Tensor>(allowed.Select(kv => kv.Value), ReferenceEqualityComparer.Instance);
            guard._device = device;
            guard._memory = memory;
            return proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            string name = targetMethod?.Name ?? string.Empty;
            if (name == "get_Device" && _device is DeviceKind device) return device;
            if (name == "GetDeviceMemoryUsage" && _memory is DeviceMemoryUsage memory) return memory;
            if (name == "Linear" && !_allowed.Contains((Tensor)args![2]!))
                throw new InvalidOperationException("A layer's weight ran on a stage that does not hold it.");
            if (args is { Length: > 0 } callArgs)
            {
                if (name == "FreeWeights" && callArgs[0] is IEnumerable<Tensor> freed) FreedWeights.AddRange(freed);
                if (name == "PreloadWeightGroups" && callArgs[0] is IEnumerable<IReadOnlyList<Tensor>> groups)
                    PreloadedGroups.AddRange(groups.Select(group => (IReadOnlyList<Tensor>)group.ToList()));
            }
            try
            {
                return targetMethod!.Invoke(_target, args);
            }
            catch (TargetInvocationException ex) when (ex.InnerException is not null)
            {
                ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                throw;
            }
        }
    }
}
