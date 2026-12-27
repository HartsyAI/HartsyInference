using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Gpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;
using HartsyInference.Core.Tests.Residency;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

/// <summary>The host profile counts recordings under the outermost operation, independently of stream submits.</summary>
public sealed class VulkanDispatchProfileTests
{
    [Fact]
    public void NestedDispatchesAccumulateAndResetBetweenOps()
    {
        string[] profile = RecordProfile(() =>
        {
            using ProfileProbe backend = new();
            using (new GpuBackendBase.OpScope(backend, "Composite"))
            {
                backend.SingleDispatch();
                backend.SingleDispatch();
            }
            backend.GetD2hSyncCount();
            backend.SingleDispatch();
        });
        AssertRow(profile, "Composite", 1, 2);
        AssertRow(profile, "GetD2hSyncCount", 1, 0);
        AssertRow(profile, "SingleDispatch", 1, 1);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void VulkanCountsComputeAndCopyRecordingsAcrossOps()
    {
        bool captured = false;
        string[] profile = RecordProfile(() =>
        {
            using VulkanBackend backend = GpuDevices.OpenVulkan();
            using Tensor input = new(new TensorShape(1, 32), DType.F32);
            input.AsSpan<float>().Fill(1f);
            using Tensor weight = new(new TensorShape(4, 16), DType.U8);
            weight.AsSpan<byte>().Fill(0x22);
            using Tensor scale = new(new TensorShape(4, 1), DType.U8);
            scale.AsSpan<byte>().Fill(127);
            QuantRecipe recipe = new()
            {
                Encoding = QuantEncoding.Mxfp4E8M0, Geometry = new BlockGeometry(1, 32), ScaleDType = DType.U8,
                LogicalRows = 4, LogicalCols = 32, Scale = scale,
            };
            for (int i = 0; i < 6; i++)
            {
                using Tensor output = new(new TensorShape(1, 4), DType.F32);
                backend.Mxfp4LinearF32(output, input, weight, recipe);
            }

            using Tensor scaled = new(input.Shape, DType.F32);
            using Tensor shifted = new(input.Shape, DType.F32);
            using (new GpuBackendBase.OpScope(backend, "Composite"))
            {
                backend.Scale(scaled, input, 2f);
                backend.AddScalar(shifted, scaled, 1f);
            }
            backend.GetD2hSyncCount();
            using Tensor copied = new(input.Shape, DType.F32);
            backend.CopyTo(copied, shifted);
            backend.CopyInto(copied, scaled);
            using Tensor joined = new(new TensorShape(2, 32), DType.F32);
            backend.Concat(joined, [scaled, shifted], 0);
            using Tensor gathered = new(input.Shape, DType.F32);
            Assert.True(backend.TryGatherRowsResident(gathered, joined, [1]));
            using Tensor source = new(new TensorShape(1, 2, 1, 16), DType.F32);
            source.AsSpan<float>().Fill(1f);
            using Tensor destination = new(source.Shape, DType.F32);
            backend.ScatterSeqHeadMajor(destination, source, seqOffset: 0, rows: 1);
            backend.ScatterSeqHeadMajor(destination, source, seqOffset: 0, rows: 0);

            if (backend.StepGraphSupported)
            {
                using Tensor activated = new(input.Shape, DType.F32);
                backend.StepGraphBegin();
                try
                {
                    backend.Silu(activated, shifted);
                    backend.StepGraphEndAndLaunch();
                    backend.StepGraphLaunch();
                    captured = true;
                }
                finally
                {
                    backend.StepGraphReset();
                }
            }
        });
        AssertRow(profile, "Mxfp4LinearF32", 6, 6);
        AssertRow(profile, "Composite", 1, 2);
        AssertRow(profile, "GetD2hSyncCount", 1, 0);
        AssertRow(profile, "CopyTo", 1, 1);
        AssertRow(profile, "CopyInto", 1, 1);
        AssertRow(profile, "Concat", 1, 1);
        AssertRow(profile, "TryGatherRowsResident", 1, 1);
        AssertRow(profile, "ScatterSeqHeadMajor", 2, 1);
        if (captured) AssertRow(profile, "Silu", 1, 1);
    }

    [VulkanF16DeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void VulkanBroadcastAddReusesPreloadedBf16BiasCast()
    {
        string[] profile = RecordProfile(() =>
        {
            const int Channels = 3, Spatial = 43;
            using VulkanBackend backend = GpuDevices.OpenVulkan();
            backend.CacheWeightCasts = true;
            using Tensor bias = new(new TensorShape(2, Channels), DType.BF16);
            float[] offsets = [1.5f, -2.5f, 0.75f, 3f, 4.25f, -0.5f];
            for (int i = 0; i < offsets.Length; i++)
                bias.AsSpan<ushort>()[i] = TensorCasts.F32ToBf16Bits(offsets[i]);
            long emptyCache = backend.MemoryStats.cachedTensorBytes;
            backend.PreloadWeights([bias]);
            long preloadedCache = backend.MemoryStats.cachedTensorBytes;
            IBackend device = backend;
            Assert.Equal(0, device.GetDeviceMemoryUsage().WeightCastBytes);

            CheckCall(-1f, expectCached: false);
            long convertedCache = backend.MemoryStats.cachedTensorBytes;
            Assert.Equal(preloadedCache + bias.ElementCount * (sizeof(float) + sizeof(ushort)), convertedCache);
            CheckCall(2f, expectCached: true);
            Assert.Equal(convertedCache, backend.MemoryStats.cachedTensorBytes);
            backend.CacheWeightCasts = false;
            DeviceMemoryUsage usage = device.GetDeviceMemoryUsage();
            Assert.Equal(convertedCache - preloadedCache, usage.WeightCastBytes);
            Assert.Equal(convertedCache - emptyCache, usage.WeightBytes);
            backend.FreeWeights([bias]);
            Assert.Equal(emptyCache, backend.MemoryStats.cachedTensorBytes);
            Assert.Equal(0, device.GetDeviceMemoryUsage().WeightCastBytes);

            void CheckCall(float initial, bool expectCached)
            {
                using Tensor hidden = new(new TensorShape(2, Channels, Spatial), DType.F16);
                hidden.AsSpan<Half>().Fill((Half)initial);
                (long hits, long misses) = backend.GetTransferCacheStats();
                backend.BroadcastAdd(hidden, bias, Channels, Spatial);
                if (expectCached)
                    Assert.Equal((hits + 1, misses + 1), backend.GetTransferCacheStats());
                ReadOnlySpan<Half> result = hidden.AsReadOnlySpan<Half>();
                for (int i = 0; i < result.Length; i++)
                    Assert.Equal((Half)(initial + offsets[i / Spatial]), result[i]);
            }
        });
        // The first call records BF16 -> F32 -> F16 and the add; the second only records the add.
        AssertRow(profile, "BroadcastAdd", 2, 4);
    }

    private static string[] RecordProfile(Action record)
    {
        string path = Path.GetTempFileName();
        try
        {
            using IDisposable profile = KnobProfile.Create("dispatch-counts")
                .With(EngineKnobs.VkProfile, true)
                .With(EngineKnobs.VkProfileGpu, false)
                .With(EngineKnobs.VkProfileFile, path)
                .Push();
            record();
            return File.ReadAllLines(path);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void AssertRow(string[] profile, string op, int count, int dispatches)
    {
        string row = Assert.Single(profile, line => line.StartsWith(op + " ", StringComparison.Ordinal));
        string[] fields = row.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(count.ToString(), fields[1]);
        Assert.Equal(dispatches.ToString(), fields[^2]);
    }

    private sealed class ProfileProbe : GpuBackendBase, IDisposable
    {
        private readonly VulkanProfiler _profiler = new();
        protected override IGpuResidency Residency { get; } = new ArrayResidency();
        protected override bool ProfilingEnabled => _profiler.IsEnabled;
        protected override void OnOpRecorded(string opName, long elapsedTicks, int dispatches) =>
            _profiler.Record(opName, elapsedTicks, dispatches);

        public void SingleDispatch()
        {
            using OpScope scope = EnterOp();
            CountDispatch();
        }

        public override (long FreeBytes, long TotalBytes) GetVramInfo() => (0, 0);
        protected override void TrimMemoryPoolCore() { }

        protected override void DisposeCore()
        {
            _profiler.Dump();
            Residency.Dispose();
        }
    }
}
