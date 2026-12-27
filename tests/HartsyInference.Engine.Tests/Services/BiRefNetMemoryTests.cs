using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using HartsyInference.Vision.Matting.BiRefNet;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

[Collection(HostMemoryCountersCollection.Name)]
public sealed class BiRefNetMemoryTests(ITestOutputHelper output)
{
    private static HostMemoryReading Room(long bytes) => new(16L << 30, bytes, bytes);

    [Fact]
    public void RejectsExplicitOperationsForUnrelatedProfiles()
    {
        ModelSpec spec = new() { Requested = "sam3", Modality = Modality.Vision, Catalog = ModelCatalog.Find("sam3") };
        MemoryEstimateRequest request = new(512, 512) { VisionMode = VisionMode.Matting };
        Assert.Throws<ArgumentException>(() => Engine.Services.MemoryEstimationService.ResolveVision(spec, request));
    }

    [Fact]
    public void V2LiteGateExceedsJoinAndZeroReserveDoesNotRequireAProfile()
    {
        BiRefNetHostProfile weights = new(64, 8192, 8192, 192, 528);
        BiRefNetCpuProfile plan = BiRefNetCpuProfile.Plan(weights, BiRefNetInputSize.Default, 120, 120, cached: true);
        Assert.Equal("decoder gate", plan.Phase);
        Assert.Equal(1024L * 1024 * 531 * sizeof(float), plan.Workspace);
        Assert.Equal(MemoryFitVerdict.Infeasible, plan.Preview(Room(plan.Workspace - 1), new(), default).Verdict);
        MemoryPolicy zero = new() { RamReserve = "0" };
        Assert.False(BiRefNetCpuProfile.RequiresProfile(zero));
        Assert.True(BiRefNetCpuProfile.RequiresProfile(zero with { RamReserve = "1" }));
        Assert.True(BiRefNetCpuProfile.RequiresProfile(zero with { RamLimit = "0" }));
        using MemoryReservation lease = plan.Reserve(Room(plan.Workspace), zero, default);
        Assert.Equal((plan.Workspace, plan.Workspace), MemoryReservation.PendingHost());
    }

    [Fact]
    public void NativeGridAndConversionAreDistinctFromTheWarmJoin()
    {
        BiRefNetHostProfile weights = new(64, 8192, 50L << 20, 8);
        BiRefNetCpuProfile cold = BiRefNetCpuProfile.Plan(weights, BiRefNetInputSize.Native, 1, 2, cached: false);
        Assert.Equal((256, 512), (cold.Width, cold.Height));
        Assert.Equal(256L * 512 * (3 + 2 * 8) * 4, cold.Workspace);
        Assert.Equal("weight conversion", cold.Phase);
        Assert.Equal(weights.LoadPeakBytes, cold.Workspace + cold.ExtraLoad + weights.OwnedBytes);
        (long host, long commit) = MemoryReservation.PendingHost();
        Assert.Equal((0L, 0L), (host, commit));
        using (MemoryReservation load = cold.Reserve(Room(weights.LoadPeakBytes), new(), default))
        {
            Assert.Equal((weights.LoadPeakBytes, weights.LoadPeakBytes), MemoryReservation.PendingHost());
            cold.RecheckForward(load, Room(cold.Workspace));
            Assert.Equal((cold.Workspace, cold.Workspace), MemoryReservation.PendingHost());
        }

        BiRefNetCpuProfile warm = BiRefNetCpuProfile.Plan(weights, BiRefNetInputSize.Native, 1, 2, cached: true);
        Assert.Equal(0, warm.ExtraLoad);
        Assert.Equal("decoder join", warm.Phase);
        Assert.Equal(MemoryFitVerdict.Infeasible, warm.Preview(Room(warm.Workspace - 1), new(), default).Verdict);
        Assert.Throws<OutOfHostMemoryException>(() => warm.Reserve(Room(warm.Workspace - 1), new(), default));
        Assert.Equal(MemoryFitVerdict.Unknown, warm.Preview(Room(warm.Workspace), new(), default).Verdict);
        MemoryPolicy hard = new() { RamLimit = warm.Workspace.ToString(System.Globalization.CultureInfo.InvariantCulture) };
        Assert.Throws<OutOfHostMemoryException>(() => warm.Reserve(Room(1L << 30), hard, default));
        using (MemoryReservation call = warm.Reserve(Room(warm.Workspace), new(), default))
        {
            Assert.Equal((warm.Workspace, warm.Workspace), MemoryReservation.PendingHost());
            Assert.Throws<OutOfHostMemoryException>(() => warm.RecheckForward(call, Room(warm.Workspace - 1)));
        }
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
        BiRefNetCpuProfile resize = BiRefNetCpuProfile.Plan(weights, BiRefNetInputSize.Fixed(512, 512), 3000, 2000, cached: true);
        Assert.Equal(512L * 512 * 16 + 3000L * 2000 * 5, resize.Workspace);
        Assert.Equal("matte resize", resize.Phase);
    }

    [Theory]
    [InlineData("F32", VisionMode.Matting)]
    [InlineData("F16", VisionMode.BackgroundRemoval)]
    [InlineData("BF16", VisionMode.Matting)]
    public async Task ColdPreviewAndServiceRefuseBeforeInference(string type, VisionMode mode)
    {
        string path = Path.GetTempFileName();
        try
        {
            WriteTinyLoaderFixture(path, type == "F16" ? DType.F16 : type == "BF16" ? DType.BF16 : DType.F32);
            CheckLoad(path);
            Assert.Null(Tensor.LifetimeProbe);
            Tensor.LifetimeProbe = new RejectMaterialization();
            const string id = "birefnet-512";
            ModelSpec spec = new() { Requested = id, LocalPath = path, Modality = Modality.Vision, Catalog = ModelCatalog.Find(id) };
            using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => Room(4L << 30) };
            MemoryEstimateRequest preview = new(2, 1);
            VisionRequest work = new()
            {
                Mode = mode,
                Image = new ImageData { Width = 2, Height = 1, Rgb = [0, 0, 0, 255, 255, 255] },
            };
            MemoryFit initial = await engine.MemoryEstimation.AssessAsync(spec, preview);
            Assert.Equal(MemoryFitVerdict.Unknown, initial.Verdict);
            Assert.Contains("Assumed matting", initial.Reason);
            Assert.Equal(new FileInfo(path).Length, initial.Host!.Estimate.MappedBytes);
            long need = initial.Estimate!.PeakResidentBytes;
            Assert.Equal(initial.Host.Estimate.OwnedBytes + 512L * 512 * (3 + 2 * 2) * 4, need);
            engine.HostMemoryProbe = () => Room(need - 1);
            Assert.Equal(MemoryFitVerdict.Infeasible, (await engine.MemoryEstimation.AssessAsync(spec, preview)).Verdict);
            OutOfHostMemoryException failure = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Vision.RunAsync(spec, work));
            Assert.Equal(need, failure.RequiredBytes);
            if (mode == VisionMode.BackgroundRemoval)
            {
                const int width = 2000, height = 1000;
                long composite = initial.Host.Estimate.OwnedBytes + 8L * width * height;
                engine.HostMemoryProbe = () => Room(composite - 1);
                MemoryEstimateRequest large = new(width, height);
                Assert.Equal(MemoryFitVerdict.Unknown, (await engine.MemoryEstimation.AssessAsync(spec, large)).Verdict);
                MemoryFit removal = await engine.MemoryEstimation.AssessAsync(spec, large with { VisionMode = mode });
                Assert.Equal(MemoryFitVerdict.Infeasible, removal.Verdict);
                Assert.Equal(composite, removal.Estimate!.PeakResidentBytes);
                Assert.Contains("background composite", removal.Reason);
                ImageData image = new() { Width = width, Height = height, Rgb = new byte[width * height * 3] };
                OutOfHostMemoryException failed = await Assert.ThrowsAsync<OutOfHostMemoryException>(
                    () => engine.Vision.RunAsync(spec, work with { Image = image }));
                Assert.Equal(composite, failed.RequiredBytes);
            }
            engine.HostMemoryProbe = () => Room(need);
            MemoryPolicy hard = new() { RamLimit = "1GiB" };
            await Assert.ThrowsAsync<NotSupportedException>(() => engine.Vision.RunAsync(spec, work with { Memory = hard }));
            await Assert.ThrowsAsync<NotSupportedException>(() => engine.MemoryEstimation.AssessAsync(spec, preview with { Batch = 2 }));
            Assert.Equal(MemoryFitVerdict.Unknown, (await engine.MemoryEstimation.AssessAsync(spec with { LocalPath = null }, preview)).Verdict);
            Assert.Equal(0, engine.VisionInternal.CachedModelCount);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
        }
        finally
        {
            Tensor.LifetimeProbe = null;
            File.Delete(path);
        }
    }

    [Fact]
    public void EmptyPayloadIsRejectedBeforeBorrowingViews()
    {
        string path = Path.GetTempFileName();
        try
        {
            ReadOnlySpan<byte> header = """{"bb.patch_embed.proj.weight":{"dtype":"F32","shape":[16,3,4,4],"data_offsets":[0,0]}}"""u8;
            using (BinaryWriter writer = new(File.Create(path)))
            {
                writer.Write((long)header.Length);
                writer.Write(header);
                writer.Write(0);
            }
            using SafeTensorsLoader loader = new();
            loader.Load(path);
            Assert.Throws<InvalidDataException>(() => BiRefNetHostProfile.Read(loader, new FileInfo(path).Length));
        }
        finally { File.Delete(path); }
    }

    // Exercises the real V1 conversion and ownership graph using one-channel folds. It is
    // deliberately a loader fixture only. The service checks above stop before any forward.
    private static void WriteTinyLoaderFixture(string path, DType type)
    {
        Dictionary<string, Tensor> tensors = [];
        void Add(string name, params long[] shape) => tensors.Add(name, new Tensor(new TensorShape(shape), type));
        void Pair(string name, int n = 1)
        {
            Add(name + ".weight", n, 1);
            Add(name + ".bias", n);
        }
        void Fold(string conv, string bn, int side = 1)
        {
            Add(conv + ".weight", 1, 1, side, side);
            foreach (string key in new[] { "weight", "bias", "running_mean", "running_var" }) Add(bn + "." + key, 1);
        }
        try
        {
            Pair("bb.patch_embed.proj");
            Pair("bb.patch_embed.norm");
            for (int i = 0; i < 4; i++)
            {
                string stage = $"bb.layers.{i}";
                string block = stage + ".blocks.0";
                foreach (string key in new[] { "norm1", "norm2", "attn.proj", "mlp.fc1", "mlp.fc2" }) Pair(block + "." + key);
                Pair(block + ".attn.qkv", 3);
                Add(block + ".attn.relative_position_bias_table", 1, 1);
                Pair($"bb.norm{i}");
                if (i == 3) continue;
                Pair(stage + ".downsample.norm");
                Add(stage + ".downsample.reduction.weight", 1, 1);
                Pair($"decoder.lateral_block{i + 2}.conv");
                Fold($"decoder.gdt_convs_{i + 2}.0", $"decoder.gdt_convs_{i + 2}.1");
                Pair($"decoder.gdt_convs_attn_{i + 2}.0");
            }
            for (int i = 0; i < 5; i++)
            {
                Pair($"decoder.ipt_blk{i + 1}.conv1");
                Pair($"decoder.ipt_blk{i + 1}.conv_out");
                string p = i == 0 ? "squeeze_module.0" : $"decoder.decoder_block{i}";
                Fold(p + ".conv_in", p + ".bn_in");
                Fold(p + ".conv_out", p + ".bn_out");
                string attention = p + ".dec_att";
                Fold(attention + ".global_avg_pool.1", attention + ".global_avg_pool.2");
                Fold(attention + ".conv1", attention + ".bn1");
                foreach ((string name, int kernel) in new[] { ("aspp1", 1), ("aspp_deforms.0", 1), ("aspp_deforms.1", 3), ("aspp_deforms.2", 7) })
                {
                    string branch = attention + "." + name;
                    Pair(branch + ".atrous_conv.offset_conv", 2 * kernel * kernel);
                    Pair(branch + ".atrous_conv.modulator_conv", kernel * kernel);
                    Fold(branch + ".atrous_conv.regular_conv", branch + ".bn", kernel);
                }
            }
            Add("decoder.conv_out1.0.weight", 1, 2, 1, 1);
            Add("decoder.conv_out1.0.bias", 1);
            Add("decoder.conv_ms_spvn_unused.weight", 123);
            SafeTensorsWriter.Save(path, tensors);
        }
        finally
        {
            foreach (Tensor tensor in tensors.Values) tensor.Dispose();
        }
    }

    [RealWeightsFact("HARTSY_BIREFNET_PROFILE")]
    [Trait("Category", "Integration")]
    public void LocalProfileMatchesPrivateWeightStorage() =>
        CheckLoad(Environment.GetEnvironmentVariable("HARTSY_BIREFNET_PROFILE")!);

    [RealWeightsFact("HARTSY_BIREFNET_512_FORWARD")]
    [Trait("Category", "Integration")]
    [Trait("Category", "Slow")]
    public async Task Local512WarmRefusalKeepsWeightsAndUnloadReleasesThem()
    {
        const string id = "birefnet-512";
        string path = Environment.GetEnvironmentVariable("HARTSY_BIREFNET_512_FORWARD")!;
        ModelSpec spec = new() { Requested = id, LocalPath = path, Modality = Modality.Vision, Catalog = ModelCatalog.Find(id) };
        MemoryEstimateRequest preview = new(32, 16);
        VisionRequest work = new()
        {
            Mode = VisionMode.Matting,
            Image = new ImageData { Width = 32, Height = 16, Rgb = [.. Enumerable.Range(0, 32 * 16 * 3).Select(i => (byte)(i * 11 % 251))] },
        };
        using InferenceEngine engine = new("cpu");
        Func<HostMemoryReading> live = engine.HostMemoryProbe;
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long native = NativeBuffer.LiveBytes, mapped = MmapHandle.LiveMappedBytes;
        MemoryFit cold = await engine.MemoryEstimation.AssessAsync(spec, preview);
        Assert.Equal(MemoryFitVerdict.Unknown, cold.Verdict);
        Assert.False(cold.Host!.Load!.Cached);
        HostMemoryEstimate estimate = cold.Host.Estimate;
        Assert.True(estimate.CpuWorkspaceBytes > 0);
        VisionResult first = await Run(work, cached: false);
        Assert.Equal(estimate.OwnedBytes, NativeBuffer.LiveBytes - native);
        Assert.Equal(estimate.MappedBytes, MmapHandle.LiveMappedBytes - mapped);

        engine.HostMemoryProbe = () => Room(estimate.CpuWorkspaceBytes - 1);
        MemoryFit warm = await engine.MemoryEstimation.AssessAsync(spec, preview);
        Assert.True(warm.Host!.Load!.Cached);
        Assert.Equal(MemoryFitVerdict.Infeasible, warm.Verdict);
        OutOfHostMemoryException refused = await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Vision.RunAsync(spec, work));
        Assert.Equal(estimate.CpuWorkspaceBytes, refused.RequiredBytes);
        Assert.Equal(estimate.OwnedBytes, NativeBuffer.LiveBytes - native);
        Assert.Equal(estimate.MappedBytes, MmapHandle.LiveMappedBytes - mapped);
        Assert.Equal((0L, 0L), MemoryReservation.PendingHost());

        engine.HostMemoryProbe = live;
        VisionResult second = await Run(work with { Memory = new MemoryPolicy { Retention = "unload" } }, cached: true);
        Assert.Equal(first.Matte!.Data, second.Matte!.Data);
        Assert.Equal(0, engine.VisionInternal.CachedModelCount);
        Assert.Equal(native, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);

        async Task<VisionResult> Run(VisionRequest request, bool cached)
        {
            long floor = estimate.CpuWorkspaceBytes + (cached ? 0 : estimate.OwnedBytes);
            ForwardProbe probe = new(NativeBuffer.LiveBytes);
            Assert.Null(Tensor.LifetimeProbe);
            Tensor.LifetimeProbe = probe;
            VisionResult result;
            try { result = await engine.Vision.RunAsync(spec, request); }
            finally { Tensor.LifetimeProbe = null; }
            output.WriteLine($"BiRefNet 512 cached={cached} floor={floor} mapped={estimate.MappedBytes} "
                + $"owned={estimate.OwnedBytes} observedNativeDelta={probe.Peak} withScratch={probe.WithScratch}");
            Assert.True(probe.Peak >= floor);
            Assert.Equal((estimate.CpuWorkspaceBytes, estimate.CpuWorkspaceBytes), probe.ForwardClaim);
            Assert.Equal((0L, 0L), MemoryReservation.PendingHost());
            return result;
        }
    }

    private sealed class ForwardProbe(long initial) : TensorLifetimeProbe
    {
        private readonly AsyncLocal<bool> _active = new() { Value = true };
        private readonly object _sync = new();
        internal long Peak { get; private set; }
        internal long WithScratch { get; private set; }
        internal (long, long) ForwardClaim { get; private set; }

        public override void OnCreated(Tensor tensor) { }
        public override void OnMaterializing(Tensor tensor)
        {
            if (_active.Value && tensor.Shape.Rank == 4 && tensor.Shape[1] == 3 && tensor.Shape[2] == 512 && tensor.Shape[3] == 512)
                ForwardClaim = MemoryReservation.PendingHost();
        }
        public override void OnDisposed(Tensor tensor, bool alreadyDisposed) => Sample(0);
        public override void OnCpuScratch(long bytes) => Sample(bytes);

        private void Sample(long scratch)
        {
            if (!_active.Value) return;
            lock (_sync)
            {
                long native = NativeBuffer.LiveBytes - initial;
                Peak = Math.Max(Peak, native);
                WithScratch = Math.Max(WithScratch, native + scratch);
            }
        }
    }

    private void CheckLoad(string path)
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long mapped = MmapHandle.LiveMappedBytes, native = NativeBuffer.LiveBytes;
        using (SafeTensorsLoader loader = new())
        {
            loader.Load(path);
            long length = new FileInfo(path).Length;
            BiRefNetHostProfile profile;
            Assert.Null(Tensor.LifetimeProbe);
            Tensor.LifetimeProbe = new RejectMaterialization();
            try { profile = Assert.IsType<BiRefNetHostProfile>(BiRefNetHostProfile.Read(loader, length)); }
            finally { Tensor.LifetimeProbe = null; }
            Assert.Equal(length, profile.MappedBytes);
            Assert.Equal(native, NativeBuffer.LiveBytes);
            Assert.True(profile.OwnedBytes > 0);
            Assert.True(profile.LoadPeakBytes >= profile.OwnedBytes);
            using (BiRefNetMatter matter = new())
            {
                matter.LoadWeights(BiRefNetCheckpointConverter.Convert(loader.GetAllTensors()));
                long actual = NativeBuffer.LiveBytes - native;
                output.WriteLine($"Mapping {length:N0} B, predicted owned {profile.OwnedBytes:N0} B, actual {actual:N0} B, "
                    + $"predicted private load peak {profile.LoadPeakBytes:N0} B, join {profile.JoinedChannels} channels.");
                Assert.Equal(profile.OwnedBytes, actual);
            }
            Assert.Equal(native, NativeBuffer.LiveBytes);
        }
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
    }

    private sealed class RejectMaterialization : TensorLifetimeProbe
    {
        private readonly AsyncLocal<bool> _active = new() { Value = true };
        public override void OnCreated(Tensor tensor) { }
        public override void OnDisposed(Tensor tensor, bool alreadyDisposed) { }

        public override void OnMaterializing(Tensor tensor)
        {
            if (_active.Value)
                throw new InvalidOperationException("Header inspection tried to allocate tensor data.");
        }
    }
}
