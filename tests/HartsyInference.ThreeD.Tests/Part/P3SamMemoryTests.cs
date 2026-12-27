using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.Hunyuan3D.Part;
using HartsyInference.ThreeD.Models.Utonia;
using HartsyInference.ThreeD.Tests.Models.Hunyuan3D;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Part;

[Collection(nameof(Hunyuan3DHostCounters))]
public sealed class P3SamMemoryTests(ITestOutputHelper output)
{
    [Fact]
    public void ReleasedLayoutChargesOnlyConvSlicesAndMlpCopiesOutsideTheMapping()
    {
        Dictionary<string, SafeTensorDescriptor> tensors = Sonata();
        AddMlp(tensors, "mlp", 1232, 512, 512);
        for (int i = 1; i <= 3; i++)
        {
            AddMlp(tensors, $"seg_mlp_{i}", 518, 512, 1);
            AddMlp(tensors, $"seg_s2_mlp_{i}", 777, 256, 1);
        }
        AddMlp(tensors, "seg_s2_mlp_g", 521, 256, 256);
        AddMlp(tensors, "iou_mlp", 777, 256, 256);
        AddMlp(tensors, "iou_mlp_out", 256, 256, 3);
        Assert.Equal(513, tensors.Count);
        P3SamMemory profile = Assert.IsType<P3SamMemory>(P3SamMemory.FromHeader(Header(tensors), 100_000));
        Assert.Equal(450_968_044, profile.MappedBytes);
        Assert.Equal(291_714_048L + 17_069_092, profile.OwnedBytes);
        Assert.Equal(2_151_215_360L, profile.CpuPreparedBytes);
        Assert.Equal(2_153_628_672L, profile.CpuWorkspaceBytes);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(43)]
    public void SmallHeadsMatchNativeCountersWhetherPreparationOrThePromptPeaks(int points)
    {
        Dictionary<string, Tensor> weights = P3SamHeadsTests.Weights(seed: 1);
        try
        {
            Dictionary<string, SafeTensorDescriptor> tensors = Sonata();
            AddMlp(tensors, "mlp", 1232, 8, 6);
            foreach ((string key, Tensor value) in weights)
                tensors.Add(key, Descriptor(key, value.Shape));
            P3SamMemory profile = Assert.IsType<P3SamMemory>(P3SamMemory.FromHeader(Header(tensors), points));
            using CpuBackend backend = new();
            using P3SamHeads heads = new(weights);
            MeasureHeads(backend, heads, profile, points);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    [Fact]
    public void UnrelatedFilesAreUnknownButMalformedRequiredLayersAreRejected()
    {
        Dictionary<string, SafeTensorDescriptor> tensors = Sonata();
        Assert.Null(P3SamMemory.FromHeader(Header(tensors), 100));
        AddMlp(tensors, "seg_mlp_1", 518, 512, 1);
        Assert.Contains("mlp.0.weight", Assert.Throws<HartsyInferenceException>(() => P3SamMemory.FromHeader(Header(tensors), 100)).Message);
        AddMlp(tensors, "mlp", 1232, 512, 512);
        const string bias = "mlp.4.bias";
        tensors[bias] = Descriptor(bias, new TensorShape(512, 1));
        Assert.Contains(bias, Assert.Throws<HartsyInferenceException>(() => P3SamMemory.FromHeader(Header(tensors), 100)).Message);
        string convolution = tensors.Keys.First(key => key.EndsWith(".cpe.0.weight", StringComparison.Ordinal));
        tensors[convolution] = Descriptor(convolution, tensors[convolution].Shape, DType.F16);
        Assert.Contains(convolution, Assert.Throws<HartsyInferenceException>(() => P3SamMemory.FromHeader(Header(tensors), 100)).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => P3SamMemory.FromHeader(Header(tensors), 0));
    }

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_P3SAM")]
    public void ReleasedCheckpointMatchesOwnedMappedAndSixThousandPointCpuHeadCounters()
        => CheckReleasedCheckpoint(Environment.GetEnvironmentVariable("HARTSY_P3SAM")!, 6000);

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_P3SAM_FULL")]
    public void ReleasedCheckpointMatchesDefaultPointCpuHeadCounters()
        => CheckReleasedCheckpoint(Environment.GetEnvironmentVariable("HARTSY_P3SAM_FULL")!, new P3SamAutoMask.Options().PointCount);

    private void CheckReleasedCheckpoint(string file, int points)
    {
        using CpuBackend backend = new();
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long native = NativeBuffer.LiveBytes, mapped = MmapHandle.LiveMappedBytes;
        P3SamMemory profile = Assert.IsType<P3SamMemory>(P3SamMemory.Read(file, points));
        P3SamMemory standard = Assert.IsType<P3SamMemory>(P3SamMemory.Read(file));
        Assert.Equal(2_153_628_672L, standard.CpuWorkspaceBytes);
        Assert.Equal(native, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
        using (SafeTensorsLoader loader = new())
        {
            loader.Load(file);
            Dictionary<string, Tensor> state = loader.GetAllTensors();
            using P3SamFeatures encoder = new(backend, state);
            using P3SamHeads heads = new(state);
            Assert.Equal(encoder.FeatureDim, heads.FeatureDim);
            long actualOwned = NativeBuffer.LiveBytes - native, actualMapped = MmapHandle.LiveMappedBytes - mapped;
            output.WriteLine($"Owned forecast={profile.OwnedBytes} measured={actualOwned} mapped forecast={profile.MappedBytes} measured={actualMapped}");
            Assert.Equal(profile.OwnedBytes, actualOwned);
            Assert.Equal(profile.MappedBytes, actualMapped);
            MeasureHeads(backend, heads, profile, points);
        }
        Assert.Equal(native, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
    }

    // Drive only the heads with known features. No voxel count, labeler or output geometry
    // enters these counters. The second call must reuse every prepared buffer.
    private void MeasureHeads(CpuBackend backend, P3SamHeads heads, P3SamMemory profile, int points)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long before = NativeBuffer.LiveBytes;
        PeakProbe probe = new(before);
        Tensor.LifetimeProbe = probe;
        try
        {
            using P3SamHeads.Prepared prepared = heads.Prepare(backend, new float[points * heads.FeatureDim], new float[points * 3], points);
            for (int i = 0; i < 2; i++)
            {
                P3SamHeads.Result result = heads.Segment(backend, prepared, [0f, 0f, 0f]);
                Assert.Equal(3, result.Iou.Length);
                Assert.Equal(profile.CpuPreparedBytes, NativeBuffer.LiveBytes - before);
            }
        }
        finally
        {
            Tensor.LifetimeProbe = null;
        }
        output.WriteLine($"CPU heads points={points} retained={profile.CpuPreparedBytes} peak forecast={profile.CpuWorkspaceBytes} measured={probe.Peak}");
        Assert.Equal(profile.CpuWorkspaceBytes, probe.Peak);
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    private sealed class PeakProbe(long before) : TensorLifetimeProbe
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        public long Peak { get; private set; }
        public override void OnCreated(Tensor tensor) { }
        public override void OnMaterializing(Tensor tensor) { }
        // The callback runs before native storage is freed, including the first disposal
        // at the end of Prepare and the one-row MLP's intermediate disposals.
        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (Environment.CurrentManagedThreadId == _thread)
                Peak = Math.Max(Peak, NativeBuffer.LiveBytes - before);
        }
    }

    private static SafeTensorHeader Header(Dictionary<string, SafeTensorDescriptor> tensors) => new()
    {
        Tensors = tensors, Metadata = null, HeaderLength = 0, DataStart = 8, FileLength = 450_968_044,
    };

    private static Dictionary<string, SafeTensorDescriptor> Sonata()
    {
        Dictionary<string, SafeTensorDescriptor> tensors = [];
        foreach (UtoniaParameterSpec spec in UtoniaCheckpointKeys.Parameters(UtoniaConfig.Sonata))
        {
            string key = "sonata." + spec.TorchKey;
            tensors.Add(key, Descriptor(key, new TensorShape(spec.Shape)));
        }
        const string mask = "sonata.embedding.mask_token";
        tensors.Add(mask, Descriptor(mask, new TensorShape(1, 48)));
        return tensors;
    }

    private static void AddMlp(Dictionary<string, SafeTensorDescriptor> tensors, string prefix, int input, int hidden, int output)
    {
        void Add(string suffix, TensorShape shape)
        {
            string key = prefix + suffix;
            tensors.Add(key, Descriptor(key, shape));
        }
        Add(".0.weight", new(hidden, input));
        Add(".0.bias", new(hidden));
        Add(".2.weight", new(hidden, hidden));
        Add(".2.bias", new(hidden));
        Add(".4.weight", new(output, hidden));
        Add(".4.bias", new(output));
    }

    private static SafeTensorDescriptor Descriptor(string name, TensorShape shape, DType? dtype = null) => new()
    {
        Name = name, Shape = shape, DType = dtype ?? DType.F32, DataOffset = 0,
        ByteLength = (dtype ?? DType.F32).ComputeByteCount(shape.ElementCount),
    };
}
