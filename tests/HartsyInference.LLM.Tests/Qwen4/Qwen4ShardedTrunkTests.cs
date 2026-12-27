using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Moe.Residency;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;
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
        IBackend first = StageGuard.Create(cpu0, StageWeights(loaded, 0, split, last: false), null, null, out StageGuard firstGuard);
        IBackend second = StageGuard.Create(cpu1, StageWeights(loaded, split, layers, last: true), null, null, out StageGuard secondGuard);
        firstGuard.RefuseOnly(StageWeights(loaded, split, layers, last: true));
        secondGuard.RefuseOnly(StageWeights(loaded, 0, split, last: false));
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
        IBackend wrongFirst = StageGuard.Create(cpu0, StageWeights(loaded, split, layers, last: false), null, null, out StageGuard wrongGuard);
        IBackend second = StageGuard.Create(cpu1, StageWeights(loaded, split, layers, last: true));
        wrongGuard.RefuseOnly(StageWeights(loaded, 0, split, last: false));
        using Qwen4Model model = Qwen4Model.FromWeights(Split(wrongFirst, second, split, layers), loaded, Resident);
        Assert.Throws<InvalidOperationException>(() => model.Logits(Qwen4EngineParityTests.ReadIds(Tiny)));
    }

    [Theory]
    [InlineData("tiny", "prefill-then-decode")]
    [InlineData("tiny", "one-token-at-a-time")]
    [InlineData("tiny_sparse", "uneven-chunks")]
    public void TwoStages_CachedDecode_MatchesFullRecompute(string fixture, string plan)
    {
        // The carried state is host-side and indexed by global layer, so a stage boundary changes nothing: each chunk must still
        // reproduce the full recompute's hidden rows and logits within 1e-3.
        string dir = Path.Combine(Root, fixture);
        string model = Path.Combine(dir, "model");
        int[] ids = Qwen4CachedDecodeTests.SequenceOf(Qwen4EngineParityTests.ReadIds(dir));
        int layers = Layers(model);
        int split = layers / 2;
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        using Qwen4Model sharded = Qwen4Model.Load(model, Split(first, second, split, layers), Resident);
        Qwen4CachedDecodeTests.AssertCachedMatchesFull(sharded, ids, Qwen4CachedDecodeTests.ChunksFor(plan, ids.Length));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StageOffload_RegistersOnlyItsOwnLayers_AndMatchesResidentLogits(bool bounded)
    {
        // Each stage's offload registers only the MoE layers that stage owns; a cache too small for every expert sends the
        // misses through the host runner, and the logits still match the all-resident trunk.
        int layers = Layers(TinyModel);
        int split = layers / 2;
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(TinyModel, "config.json")));
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend first = new CpuBackend();
        using IBackend second = new CpuBackend();
        using Qwen4Model resident = Qwen4Model.FromWeights(Split(first, second, split, layers), loaded, Resident);

        Qwen4Weights offloadedWeights = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend stage0 = new CpuBackend();
        using IBackend stage1 = new CpuBackend();
        LlmPlacement placement = Split(stage0, stage1, split, layers);
        using Qwen4Model model = Qwen4Model.FromWeights(placement, offloadedWeights,
            new Qwen4LoadOptions { ResidentWeights = true, OffloadedStages = [true, true], HostExpertMissesOnly = bounded });

        MoeExpertOffload[] offloads = new MoeExpertOffload[2];
        F32HostRunner[] runners = new F32HostRunner[2];
        for (int s = 0; s < 2; s++)
        {
            MoeExpertOffload? offload = null;
            F32HostRunner runner = new(() => offload!, cfg.HiddenSize, cfg.MoeIntermediateSize);
            runners[s] = runner;
            // Room for two experts across the whole stage: every other expert is a miss the host runner serves.
            offload = new MoeExpertOffload(new HostExpertCache(2 * ExpertBytes(cfg)), runner,
                new DecayedLfuHysteresisPolicy(0.999, 0.25)) { StreamRowThreshold = bounded ? 1 : 1 << 20 };
            offloads[s] = offload;
            int start = s == 0 ? 0 : split;
            int end = s == 0 ? split : layers;
            IReadOnlyList<(int Layer, int ExpertCount)> attached = model.AttachStageExpertOffload(offload, start, end);
            Assert.Equal(Enumerable.Range(start, end - start).Select(i => (i, cfg.NumExperts)), attached);
            if (s == 0)
                Assert.Throws<KeyNotFoundException>(() => offload.Resolve(new ExpertKey(split, 0)));
            else
                Assert.Throws<KeyNotFoundException>(() => offload.Resolve(new ExpertKey(0, 0)));
        }

        int[] ids = Qwen4EngineParityTests.ReadIds(Tiny);
        float[] logits = model.Logits(ids);
        model.Logits(ids);
        Qwen4EngineParityTests.AssertClose("stage-offloaded sharded logits", resident.Logits(ids), logits);
        Assert.True(offloads[0].Stats.HostRows + offloads[1].Stats.HostRows > 0, "no expert missed to the host runner");
        Assert.True(runners[0].Calls + runners[1].Calls > 0, "the host runner was never called");
        Assert.All(offloads, offload => Assert.Equal(0, offload.Stats.StreamedRows));
        if (bounded)
        {
            model.HostExpertMissesOnly = false;
            model.Logits(ids);
            Assert.All(offloads, offload => Assert.True(offload.Stats.StreamedRows > 0));
        }
        foreach (MoeExpertOffload offload in offloads) offload.Dispose();
    }

    private static long ExpertBytes(Qwen4Config cfg) => 3L * cfg.MoeIntermediateSize * cfg.HiddenSize * sizeof(float);

    /// <summary>Runs a missed expert on the F32 reference over the weights the offload resolved, as <c>PackedExpertHostRunner</c> does for packed ones.</summary>
    internal sealed class F32HostRunner(Func<MoeExpertOffload> offload, int hidden, int intermediate) : IExpertHostRunner
    {
        public int Calls { get; private set; }

        public void Run(ExpertProgram program, ExpertKey key, ReadOnlySpan<float> x, int rows, Span<float> y)
        {
            Calls++;
            ExpertWeights w = offload().Resolve(key);
            F32ExpertWeights f32 = new(hidden, intermediate, w.W1.Weight.AsReadOnlySpan<float>().ToArray(),
                w.W3.Weight.AsReadOnlySpan<float>().ToArray(), w.W2.Weight.AsReadOnlySpan<float>().ToArray());
            ExpertProgramReference.Apply(program, f32, x, rows, y);
        }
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
            new DeviceMemoryUsage(8L << 30, 16L << 30, -1, -1, -1, -1), out StageGuard guard);
        Tensor lmHead = loaded.Matrices["lm_head.weight"];
        Tensor layerWeight = loaded.Matrices.First(kv => kv.Key.Contains("layers.0.", StringComparison.Ordinal)).Value;
        Qwen4Model model = Qwen4Model.FromWeights(new LlmPlacement([new LlmStage(device, 0, layers)]), loaded,
            new Qwen4LoadOptions { ResidentWeights = true });
        model.Dispose();
        Assert.Contains(lmHead, guard.FreedWeights);
        Assert.Contains(layerWeight, guard.FreedWeights);
    }

    [Fact]
    public void PreloadExperts_GroupsEachLayersExperts()
    {
        int layers = Layers(TinyModel);
        int experts = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(TinyModel, "config.json"))).NumExperts;
        Qwen4Weights loaded = Qwen4ReferenceModel.LoadWeights(TinyModel, null);
        using IBackend target = new CpuBackend();
        IBackend device = StageGuard.Create(target, loaded.Matrices, DeviceKind.Cuda(0),
            new DeviceMemoryUsage(8L << 30, 16L << 30, -1, -1, -1, -1), out StageGuard guard);
        using Qwen4Model model = Qwen4Model.FromWeights(new LlmPlacement([new LlmStage(device, 0, layers)]), loaded,
            new Qwen4LoadOptions { ResidentWeights = true, PreloadExperts = true });
        List<IReadOnlyList<Tensor>> expertGroups = [.. guard.PreloadedGroups.Where(group => group.Count == experts)];
        Assert.Equal(layers * 3, expertGroups.Count);
        Assert.All(expertGroups, group => Assert.Equal(experts, group.Count));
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

    /// <summary>A backend stand-in that forwards every call to a CPU backend through <see cref="ForwardingBackend"/> (a DispatchProxy cannot
    /// forward the interface's span parameters). It fails a Linear whose weight the stage does not hold, records weight placement, and can
    /// report a device kind and memory so the device paths run on the CPU lane; the narrow <see cref="DispatchProxy"/> below only ever sees
    /// the span-free members it intercepts.</summary>
    public class StageGuard : DispatchProxy
    {
        private HashSet<Tensor> _allowed = null!;
        private HashSet<Tensor>? _refused;
        private DeviceKind? _device;
        private DeviceMemoryUsage? _memory;

        public List<Tensor> FreedWeights { get; } = [];
        public List<IReadOnlyList<Tensor>> PreloadedGroups { get; } = [];

        public static IBackend Create(IBackend target, IEnumerable<KeyValuePair<string, Tensor>> allowed, DeviceKind? device = null,
            DeviceMemoryUsage? memory = null) => Create(target, allowed, device, memory, out _);

        public static IBackend Create(IBackend target, IEnumerable<KeyValuePair<string, Tensor>> allowed, DeviceKind? device,
            DeviceMemoryUsage? memory, out StageGuard guard)
        {
            IBackend proxy = DispatchProxy.Create<IBackend, StageGuard>();
            guard = (StageGuard)(object)proxy;
            guard._allowed = new HashSet<Tensor>(allowed.Select(kv => kv.Value), ReferenceEqualityComparer.Instance);
            guard._device = device;
            guard._memory = memory;
            HashSet<string> intercepted = new(StringComparer.Ordinal)
            {
                nameof(IBackend.FreeWeights), nameof(IBackend.PreloadWeightGroups),
            };
            if (device is not null) intercepted.Add("get_" + nameof(IBackend.Device));
            if (memory is not null) intercepted.Add(nameof(IBackend.GetDeviceMemoryUsage));
            return ForwardingBackend.Create(target, guard.CheckLinear, proxy, intercepted);
        }

        /// <summary>Refuse only these weights (another stage's), so tensors the model builds itself, such as the gated-residual
        /// projections, pass; without it every weight outside the allowed set is refused.</summary>
        public void RefuseOnly(IEnumerable<KeyValuePair<string, Tensor>> refused) =>
            _refused = new HashSet<Tensor>(refused.Select(kv => kv.Value), ReferenceEqualityComparer.Instance);

        private bool CheckLinear(Tensor output, Tensor input, Tensor weight, Tensor? bias)
        {
            if (_refused is not null ? _refused.Contains(weight) : !_allowed.Contains(weight))
                throw new InvalidOperationException("A layer's weight ran on a stage that does not hold it.");
            return false;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            string name = targetMethod?.Name ?? string.Empty;
            if (name == "get_" + nameof(IBackend.Device) && _device is DeviceKind device) return device;
            if (name == nameof(IBackend.GetDeviceMemoryUsage) && _memory is DeviceMemoryUsage memory) return memory;
            if (name == nameof(IBackend.FreeWeights) && args is { Length: > 0 } && args[0] is IEnumerable<Tensor> freed)
                FreedWeights.AddRange(freed);
            if (name == nameof(IBackend.PreloadWeightGroups) && args is { Length: > 0 } && args[0] is IEnumerable<IReadOnlyList<Tensor>> groups)
                PreloadedGroups.AddRange(groups.Select(group => (IReadOnlyList<Tensor>)group.ToList()));
            return null;
        }
    }
}
