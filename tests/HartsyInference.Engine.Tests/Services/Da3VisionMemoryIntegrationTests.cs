using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests;
using HartsyInference.Vision.DepthAnything3;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Compare the CPU decoder minima with live storage and exercise both cache transitions
/// through the service. The counters cover the process, so this collection runs alone.</summary>
[Collection(HostMemoryCountersCollection.Name)]
[Trait("Category", "Integration")]
public sealed class Da3VisionMemoryIntegrationTests(ITestOutputHelper output)
{
    // A non-native 36 by 1 patch grid keeps the real encoder small and exercises position interpolation.
    private const int Width = 504, Height = 14;

    [RealWeightsFact("HARTSY_DA3_WEIGHTS")]
    public Task Small() => RunLocal("HARTSY_DA3_WEIGHTS", Da3Catalog.SmallId);

    // A 36 by 35 patch grid forces two im2col windows in the full-resolution output head.
    [RealWeightsFact("HARTSY_DA3_WEIGHTS")]
    [Trait("Category", "Slow")]
    public Task SmallWindowed() => RunLocal("HARTSY_DA3_WEIGHTS", Da3Catalog.SmallId, height: 490);

    [RealWeightsFact("HARTSY_DA3_BASE_WEIGHTS")]
    public Task Base() => RunLocal("HARTSY_DA3_BASE_WEIGHTS", Da3Catalog.BaseId);

    [RealWeightsFact("HARTSY_DA3_COMFY_WEIGHTS")]
    public Task ComfySmall() => RunLocal("HARTSY_DA3_COMFY_WEIGHTS", Da3Catalog.SmallId);

    [RealWeightsFact("HARTSY_DA3_MONO_WEIGHTS")]
    public Task MonoLarge() => RunLocal("HARTSY_DA3_MONO_WEIGHTS", Da3Catalog.MonoLargeId);

    [RealWeightsFact("HARTSY_DA3_METRIC_WEIGHTS")]
    public Task MetricLarge() => RunLocal("HARTSY_DA3_METRIC_WEIGHTS", Da3Catalog.MetricLargeId);

    [RealWeightsFact("HARTSY_DA3_COMFY_MONO_WEIGHTS")]
    public Task ComfyMonoLarge() => RunLocal("HARTSY_DA3_COMFY_MONO_WEIGHTS", Da3Catalog.MonoLargeId);

    private async Task RunLocal(string variable, string id, int height = Height)
    {
        string path = Environment.GetEnvironmentVariable(variable)!;
        ModelSpec spec = new() { Requested = id, LocalPath = path, Modality = Modality.Vision, Catalog = ModelCatalog.Find(id) };
        Da3HostProfile weights = Assert.IsType<Da3HostProfile>(Da3HostProfile.Read(path));
        bool metric = id == Da3Catalog.MetricLargeId;
        int patch = weights.Preset.Backbone.PatchSize;
        long positions = (1L + Width / patch * (height / patch)) * weights.Preset.Backbone.HiddenSize * sizeof(float);
        ImageData[] images = [Image(0, height), Image(31, height)];
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new HostMemoryReading(16L << 30, 12L << 30, 12L << 30);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long native = NativeBuffer.LiveBytes, mapped = MmapHandle.LiveMappedBytes;

        bool windowed = height > Height;
        VisionResult cold = await Run(1, cached: false, unload: false);
        VisionResult warm = await Run(1, cached: true, unload: weights.SingleView || windowed);
        Assert.Equal(cold.DepthMap!.Values.Data, warm.DepthMap!.Values.Data);
        if (windowed) return;
        if (weights.SingleView)
        {
            VisionResult reload = await Run(1, cached: false, unload: true);
            Assert.Equal(cold.DepthMap.Values.Data, reload.DepthMap!.Values.Data);
        }
        else
        {
            VisionResult pair = await Run(2, cached: true, unload: true);
            VisionResult reload = await Run(2, cached: false, unload: true);
            Assert.Equal(2, pair.Views!.Count);
            Assert.Equal(2, reload.Views!.Count);
            for (int i = 0; i < 2; i++)
                Assert.Equal(pair.Views[i].DepthMap!.Values.Data, reload.Views[i].DepthMap!.Values.Data);
        }

        async Task<VisionResult> Run(int views, bool cached, bool unload)
        {
            long initialNative = NativeBuffer.LiveBytes, initialMapped = MmapHandle.LiveMappedBytes;
            MemoryPolicy policy = new() { Retention = unload ? "unload" : "auto" };
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec,
                new MemoryEstimateRequest(Width, height, Batch: views) { Memory = policy });
            Assert.NotEqual(MemoryFitVerdict.Infeasible, fit.Verdict);
            HostMemoryFit host = Assert.IsType<HostMemoryFit>(fit.Host);
            Assert.Equal(cached, host.Load!.Cached);
            Assert.Equal(weights.OwnedBytes, host.Estimate.OwnedBytes);
            Assert.Equal(weights.MappedBytes, host.Estimate.MappedBytes);
            VisionWorkspaceBudget work = Assert.IsType<VisionWorkspaceBudget>(host.Vision);
            Assert.Equal((views, Width, height), (work.Views, work.ProcessedWidth, work.ProcessedHeight));
            Assert.Equal(positions, work.PositionBytes);
            Assert.Equal(cached, work.PositionsReused);
            Assert.True(work.TensorBytes > 0 && work.DecoderBytes > work.TensorBytes);
            Assert.Equal(work.DecoderBytes, work.WorkspaceBytes);
            long copies = cached ? 0 : weights.OwnedBytes;
            Assert.Equal(copies + work.WorkspaceBytes, work.RequiredBytes);
            Assert.Equal(initialNative, NativeBuffer.LiveBytes);
            Assert.Equal(initialMapped, MmapHandle.LiveMappedBytes);

            PeakProbe probe = new(initialNative, initialMapped);
            VisionResult result;
            Assert.Null(Tensor.LifetimeProbe);
            Tensor.LifetimeProbe = probe;
            try
            {
                result = views == 1
                    ? await engine.Vision.RunAsync(spec, new VisionRequest
                    {
                        Image = images[0], Mode = metric ? VisionMode.MetricDepth : VisionMode.Depth,
                        FocalLengthPx = metric ? Width : null, Memory = policy,
                    })
                    : await engine.Vision.RunViewsAsync(spec, new VisionBatchRequest
                    {
                        Images = images, Kind = VisionSequenceKind.Views, Mode = VisionMode.Depth, Memory = policy,
                    });
            }
            finally
            {
                Tensor.LifetimeProbe = null;
            }

            long retained = NativeBuffer.LiveBytes - native, retainedMapped = MmapHandle.LiveMappedBytes - mapped;
            output.WriteLine($"{variable} views={views} cached={cached} unload={unload} weights={weights.OwnedBytes} "
                + $"tensorFloor={work.TensorBytes} decoderFloor={work.DecoderBytes} workspace={work.WorkspaceBytes} required={work.RequiredBytes} "
                + $"nativePeakDelta={probe.Native} maxIm2Col={probe.Scratch} peakWithScratchDelta={probe.WithScratch} mappedPeakDelta={probe.Mapped} "
                + $"nativeRetained={retained} mappedRetained={retainedMapped}");
            Assert.True(probe.Native >= copies + work.TensorBytes);
            Assert.True(probe.Scratch > 0);
            if (windowed)
            {
                const long scratch = 232_992L * 32 * 9 * sizeof(float);
                Assert.Equal(scratch, probe.Scratch);
                Assert.Equal(work.TensorBytes - Width * height * 32L * sizeof(float) + scratch, work.DecoderBytes);
            }
            Assert.True(probe.WithScratch >= copies + work.DecoderBytes);
            Assert.Equal(cached ? 0 : weights.MappedBytes, probe.Mapped);
            // No collection between calls. Unload must release both the mapped checkpoint and the
            // interpolated table immediately, including for a mono/metric checkpoint with no Q/K copies.
            Assert.Equal(unload ? 0 : weights.OwnedBytes + positions, retained);
            Assert.Equal(unload ? 0 : weights.MappedBytes, retainedMapped);
            return result;
        }
    }

    private static ImageData Image(int shift, int height)
    {
        byte[] rgb = new byte[Width * height * 3];
        for (int i = 0; i < rgb.Length; i++)
            rgb[i] = (byte)((i / 3 % Width + i / (3 * Width) * 23 + i % 3 * 47 + shift) % 256);
        return new ImageData { Width = Width, Height = height, Rgb = rgb };
    }

    // The service schedules work on a pool thread. Follow its execution context across awaits.
    // Dispose is observed before release. im2col is outside NativeBuffer and only lives for one convolution.
    private sealed class PeakProbe(long native, long mapped) : TensorLifetimeProbe
    {
        private readonly AsyncLocal<bool> _active = new() { Value = true };
        private readonly object _gate = new();
        internal long Native { get; private set; }
        internal long Scratch { get; private set; }
        internal long WithScratch { get; private set; }
        internal long Mapped { get; private set; }

        public override void OnCreated(Tensor tensor) => Sample(0);
        public override void OnMaterializing(Tensor tensor) => Sample(0);
        public override void OnDisposed(Tensor tensor, bool alreadyDisposed) => Sample(0);
        public override void OnCpuScratch(long bytes) => Sample(bytes);

        private void Sample(long scratch)
        {
            if (!_active.Value) return;
            long bytes = NativeBuffer.LiveBytes - native;
            lock (_gate)
            {
                Native = Math.Max(Native, bytes);
                Scratch = Math.Max(Scratch, scratch);
                WithScratch = Math.Max(WithScratch, bytes + scratch);
                Mapped = Math.Max(Mapped, MmapHandle.LiveMappedBytes - mapped);
            }
        }
    }
}
