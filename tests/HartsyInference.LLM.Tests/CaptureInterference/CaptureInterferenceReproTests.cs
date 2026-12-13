using System.Collections.Concurrent;
using System.IO;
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
/// invalidates a graph capture on a backend's blocking compute stream. Three arms: no other thread; another thread that only sleeps;
/// another thread that runs <c>cuMemcpyDtoH</c> on the legacy stream in a loop while the backend captures. Each step's outputs are
/// compared bit for bit with an eager reference taken before any capture, so a step that ran eagerly after a refused capture is checked
/// too. Each arm also reports free VRAM before and after. A diagnostic, not a gate: it prints every arm's numbers and asserts nothing.</summary>
/// <remarks>Kept outside the <c>Qwen4</c> namespace so the lane filter does not pick it up, and tagged <c>GpuRepro</c>, which the CPU lane
/// excludes. It joins the step-graph collection so no other capture runs beside it. The interfering thread is a raw driver thread on the
/// same primary context, not a second backend's op. Run it by hand on a GPU host:
/// <c>dotnet test tests/HartsyInference.LLM.Tests -c Release -f net10.0 --filter "FullyQualifiedName~CaptureInterferenceReproTests"</c>.
/// Each run truncates the report file <c>capture-repro.txt</c> in the temp folder, then writes one line per arm.</remarks>
[Collection(Qwen4StepGraphCollection.Name)]
[Trait("Category", "GpuRepro")]
public sealed class CaptureInterferenceReproTests(ITestOutputHelper output)
{
    private const int Stream = 2048, Rows = 260, Linears = 32, Captures = 50;

    private static string ReportPath => Path.Combine(Path.GetTempPath(), "capture-repro.txt");

    [Fact]
    public void LegacySyncCopy_FromAnotherThread_VersusIdle()
    {
        if (!DeviceProbe.CudaReady) { output.WriteLine($"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure})."); return; }
        File.WriteAllText(ReportPath, string.Empty);
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        Random rng = new(7);
        Tensor x = HostMath.Tensor(Fill(rng, Stream, 1f), 1, Stream);
        Tensor w = Q8(rng, Rows, Stream);
        Tensor[] outs = new Tensor[Linears];
        try
        {
            be.PreloadWeights([x, w]);
            // The outputs are allocated before any capture, so the captured work is only the Linear calls.
            for (int i = 0; i < Linears; i++) outs[i] = new(new TensorShape(1, Rows), DType.F32);
            void Work()
            {
                for (int i = 0; i < Linears; i++) be.Linear(outs[i], x, w, null);
            }
            Work();
            be.Sync();

            // The reference: one eager step before any capture or interfering thread exists.
            float[][] reference = new float[Linears][];
            for (int i = 0; i < Linears; i++)
            {
                reference[i] = new float[Rows];
                be.ReadResidentInto(outs[i], reference[i]);
            }

            Report("no other thread", RunArm(be, Work, Interference.None, outs, reference));
            Report("other thread idle", RunArm(be, Work, Interference.Idle, outs, reference));
            Report("other thread legacy cuMemcpyDtoH", RunArm(be, Work, Interference.LegacyCopy, outs, reference));
        }
        finally
        {
            foreach (Tensor o in outs) o?.Dispose();
            x.Dispose();
            w.Dispose();
        }

        void Report(string arm, ArmResult r)
        {
            string line = $"{arm}: {r.Captured}/{Captures} captured and replayed, {r.Eager} ran eagerly after a refused capture, {r.Failed} requests failed"
                + (r.ExhaustedAt < 0 ? "" : $"; the budget ran out at capture {r.ExhaustedAt}, so the rest did not try")
                + (r.FirstFailure is null ? "" : $"; first failure: {r.FirstFailure}")
                + (r.Copies + r.CopyFailures == 0 ? "" : $"; the other thread made {r.Copies} successful copies and {r.CopyFailures} failed ones")
                + (r.OtherThreadErrors.Length == 0 ? "" : $"; other thread errors: {string.Join(" | ", r.OtherThreadErrors)}")
                + $"; output mismatches in {r.MismatchedSteps} of {Captures} steps (max abs diff {r.MaxAbsDiff:G3})"
                + $"; free VRAM {r.FreeMibBefore} MiB before, {r.FreeMibAfter} MiB after";
            output.WriteLine(line);
            // Written at once, so the counts survive a host crash in a later arm.
            File.AppendAllText(ReportPath, line + Environment.NewLine);
        }
    }

    private enum Interference { None, Idle, LegacyCopy }

    private sealed record ArmResult(int Captured, int Eager, int Failed, int ExhaustedAt, string? FirstFailure, long Copies, long CopyFailures,
        string[] OtherThreadErrors, int MismatchedSteps, double MaxAbsDiff, long FreeMibBefore, long FreeMibAfter);

    private sealed class InterferenceState
    {
        public long Copies;
        public long CopyFailures;
        public readonly ConcurrentQueue<string> Errors = new();
    }

    private static ArmResult RunArm(IBackend be, Action work, Interference kind, Tensor[] outs, float[][] reference)
    {
        using CancellationTokenSource stop = new();
        InterferenceState state = new();
        Thread? other = null;
        long freeBefore = FreeMib();
        if (kind != Interference.None)
        {
            other = new Thread(() => Interfere(kind, stop.Token, state)) { IsBackground = true, Name = "capture-interference" };
            other.Start();
            // Let the other thread reach its loop before the first capture.
            Thread.Sleep(20);
        }
        StepGraphFailureBudget budget = new();
        int captured = 0, eager = 0, failed = 0, exhaustedAt = -1, mismatchedSteps = 0;
        double maxAbsDiff = 0;
        string? firstFailure = null;
        float[] scratch = new float[Rows];
        try
        {
            for (int i = 0; i < Captures; i++)
            {
                object? graph = null;
                try
                {
                    // The request's step runs as a replayed graph when the capture holds, and eagerly when the capture is refused:
                    // the fallback every step-graph owner now uses. Either way the request's outputs must match the reference.
                    graph = StepGraphCapture.TryCapture(be, work, budget, "capture repro");
                    if (graph is null)
                    {
                        work();
                        eager++;
                    }
                    else
                    {
                        be.LaunchGraph(graph);
                        captured++;
                    }
                    // Read the outputs before the graph goes: a captured step's output buffers can come from the graph's arena,
                    // which DisposeGraph frees.
                    if (CompareOutputs(be, outs, reference, scratch, ref maxAbsDiff) > 0) mismatchedSteps++;
                }
                catch (Exception ex)
                {
                    failed++;
                    firstFailure ??= ex.GetType().Name + ": " + ex.Message;
                }
                finally
                {
                    if (graph is not null)
                    {
                        try { be.DisposeGraph(graph); }
                        catch (Exception ex)
                        {
                            failed++;
                            firstFailure ??= "dispose: " + ex.GetType().Name + ": " + ex.Message;
                        }
                    }
                }
                if (exhaustedAt < 0 && budget.Exhausted) exhaustedAt = i;
            }
        }
        finally
        {
            stop.Cancel();
            other?.Join();
        }
        return new ArmResult(captured, eager, failed, exhaustedAt, firstFailure, Interlocked.Read(ref state.Copies),
            Interlocked.Read(ref state.CopyFailures), [.. state.Errors], mismatchedSteps, maxAbsDiff, freeBefore, FreeMib());
    }

    /// <summary>Reads every output back and compares it bit for bit with the reference. Returns 1 when any value differs.</summary>
    private static int CompareOutputs(IBackend be, Tensor[] outs, float[][] reference, float[] scratch, ref double maxAbsDiff)
    {
        bool differ = false;
        for (int i = 0; i < outs.Length; i++)
        {
            be.ReadResidentInto(outs[i], scratch);
            for (int k = 0; k < scratch.Length; k++)
            {
                float got = scratch[k], want = reference[i][k];
                if (BitConverter.SingleToInt32Bits(got) == BitConverter.SingleToInt32Bits(want)) continue;
                differ = true;
                maxAbsDiff = Math.Max(maxAbsDiff, Math.Abs(got - want));
            }
        }
        return differ ? 1 : 0;
    }

    /// <summary>Free device memory in MiB, from the driver, on the calling thread's current context; -1 when the query fails.</summary>
    private static long FreeMib()
    {
        int rc = CudaDriverApi.cuMemGetInfo(out nuint free, out _);
        return rc == 0 ? (long)free >> 20 : -1;
    }

    /// <summary>Runs on its own thread, on the primary context of device 0, the context every backend on that device shares. It never
    /// throws: a failure is recorded, so a background exception cannot end the test host.</summary>
    private static unsafe void Interfere(Interference kind, CancellationToken stop, InterferenceState state)
    {
        try
        {
            int rc = CudaDriverApi.cuDevicePrimaryCtxRetain(out nint primary, 0);
            if (rc != 0) { state.Errors.Enqueue($"cuDevicePrimaryCtxRetain {rc}"); return; }
            try
            {
                rc = CudaDriverApi.cuCtxSetCurrent(primary);
                if (rc != 0) { state.Errors.Enqueue($"cuCtxSetCurrent {rc}"); return; }
                rc = CudaDriverApi.cuMemAlloc(out ulong device, 4);
                if (rc != 0) { state.Errors.Enqueue($"cuMemAlloc {rc}"); return; }
                try
                {
                    byte[] host = new byte[4];
                    fixed (byte* p = host)
                    {
                        while (!stop.IsCancellationRequested)
                        {
                            if (kind == Interference.LegacyCopy)
                            {
                                int copy = CudaDriverApi.cuMemcpyDtoH((nint)p, device, 4);
                                if (copy == 0) Interlocked.Increment(ref state.Copies);
                                else
                                {
                                    Interlocked.Increment(ref state.CopyFailures);
                                    if (state.Errors.IsEmpty) state.Errors.Enqueue($"cuMemcpyDtoH {copy}");
                                }
                            }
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
        catch (Exception ex)
        {
            state.Errors.Enqueue(ex.GetType().Name + ": " + ex.Message);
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
