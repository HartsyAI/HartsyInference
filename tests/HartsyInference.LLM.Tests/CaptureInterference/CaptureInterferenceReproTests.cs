using System.Threading;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Tests.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.CaptureInterference;

/// <summary>Shows whether a synchronous copy on the legacy default stream, issued from another thread in the same primary context,
/// invalidates a graph capture on a backend's blocking compute stream. Control arm: the other thread only sleeps. Interference arm:
/// the other thread runs <c>cuMemcpyDtoH</c> on the legacy stream in a loop while the backend captures. A diagnostic, not a gate:
/// it reports both counts; it asserts only that the control arm captured every time, so an unusable environment is not read as a result.</summary>
/// <remarks>Kept outside the <c>Qwen4</c> namespace so the lane filter does not pick it up. It joins the step-graph collection so no other
/// capture runs beside it. The interfering thread is a raw driver thread on the same primary context, not a second backend's op.</remarks>
[Collection(Qwen4StepGraphCollection.Name)]
[Trait("Category", "GpuRepro")]
public sealed class CaptureInterferenceReproTests(ITestOutputHelper output)
{
    private const int Stream = 2048, Rows = 260, Linears = 32, Captures = 200;

    [Fact]
    public void LegacySyncCopy_FromAnotherThread_VersusIdle()
    {
        if (!DeviceProbe.CudaReady) { output.WriteLine($"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure})."); return; }
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        Random rng = new(7);
        Tensor x = HostMath.Tensor(Fill(rng, Stream, 1f), 1, Stream);
        Tensor w = Q8(rng, Rows, Stream);
        try
        {
            be.PreloadWeights([x, w]);
            void Work()
            {
                for (int i = 0; i < Linears; i++)
                {
                    using Tensor y = new(new TensorShape(1, Rows), DType.F32);
                    be.Linear(y, x, w, null);
                }
            }
            Work();
            be.Sync();

            (int ok, int failed, string? firstFailure) control = RunArm(be, Work, legacySyncCopy: false);
            output.WriteLine($"control (other thread idle): {control.ok}/{Captures} captured, {control.failed} failed"
                + (control.firstFailure is null ? "" : $"; first failure: {control.firstFailure}"));
            Assert.Equal(0, control.failed);

            (int ok, int failed, string? firstFailure) legacy = RunArm(be, Work, legacySyncCopy: true);
            output.WriteLine($"interference (other thread cuMemcpyDtoH on the legacy stream): {legacy.ok}/{Captures} captured, {legacy.failed} failed"
                + (legacy.firstFailure is null ? "" : $"; first failure: {legacy.firstFailure}"));
        }
        finally
        {
            x.Dispose();
            w.Dispose();
        }
    }

    private static (int ok, int failed, string? firstFailure) RunArm(IBackend be, Action work, bool legacySyncCopy)
    {
        using CancellationTokenSource stop = new();
        Thread other = new(() => Interfere(legacySyncCopy, stop.Token)) { IsBackground = true, Name = "capture-interference" };
        other.Start();
        int ok = 0, failed = 0;
        string? firstFailure = null;
        try
        {
            // Let the other thread reach its loop before the first capture.
            Thread.Sleep(20);
            for (int i = 0; i < Captures; i++)
            {
                try
                {
                    object graph = be.CaptureGraph(work) ?? throw new NotSupportedException("the backend did not capture");
                    be.DisposeGraph(graph);
                    ok++;
                }
                catch (Exception ex)
                {
                    failed++;
                    firstFailure ??= ex.GetType().Name + ": " + ex.Message;
                }
            }
        }
        finally
        {
            stop.Cancel();
            other.Join();
        }
        return (ok, failed, firstFailure);
    }

    /// <summary>Runs on its own thread, on the primary context of device 0, the context every backend on that device shares.</summary>
    private static unsafe void Interfere(bool legacySyncCopy, CancellationToken stop)
    {
        int rc = CudaDriverApi.cuDevicePrimaryCtxRetain(out nint primary, 0);
        if (rc != 0) throw new InvalidOperationException($"cuDevicePrimaryCtxRetain failed: {rc}");
        try
        {
            if (CudaDriverApi.cuCtxSetCurrent(primary) != 0) throw new InvalidOperationException("cuCtxSetCurrent failed");
            if (CudaDriverApi.cuMemAlloc(out ulong device, 4) != 0) throw new InvalidOperationException("cuMemAlloc failed");
            try
            {
                byte[] host = new byte[4];
                fixed (byte* p = host)
                {
                    while (!stop.IsCancellationRequested)
                    {
                        if (legacySyncCopy) CudaDriverApi.cuMemcpyDtoH((nint)p, device, 4);
                        else Thread.Sleep(1);
                    }
                }
            }
            finally
            {
                CudaDriverApi.cuMemFree(device);
            }
        }
        finally
        {
            CudaDriverApi.cuCtxSetCurrent(0);
            CudaDriverApi.cuDevicePrimaryCtxRelease(0);
        }
    }

    private static float[] Fill(Random rng, int count, float scale)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return values;
    }

    private static unsafe Tensor Q8(Random rng, int rows, int cols)
    {
        float[] values = Fill(rng, rows * cols, 0.05f);
        Tensor t = new(new TensorShape(rows, cols), DType.Q8_0);
        fixed (float* src = values) GgufCodecRegistry.Get(DType.Q8_0).QuantizeFromF32(src, (byte*)t.DataPointer, values.Length);
        return t;
    }
}
