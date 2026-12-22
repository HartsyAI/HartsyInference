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
