using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Device microseconds of one decode row's gated residual read with the GGUF's Q8_0 projections (<see cref="IBackend.HcGatedRead"/>,
/// 4 groups of 2048, rank 256, with the inject rows) and of its write, replayed from a CUDA graph over 16 different weight sets so the weights
/// come from DRAM, beside dense Q8_0 GEMVs over the same bytes and row shapes. A measurement, not a gate.</summary>
/// <remarks>Captures a graph, so it joins the step-graph collection: its capture runs alone, after the parallel collections, instead of
/// overlapping another class's backend construction or step-graph capture. The compute stream is blocking, so a synchronous legacy-stream copy
/// from another thread in the same context invalidates a capture; <c>CaptureInterferenceReproTests</c> reproduces that on hardware. This
/// benchmark removes the same-thread invalidators instead: its captured work used to upload a tensor and free device memory during the
/// capture. The capture mode is thread-local, so it does not refuse other threads' calls.</remarks>
[Collection(Qwen4StepGraphCollection.Name)]
[Trait("Category", "GpuBenchmark")]
public sealed class Qwen4GatedReadReplayCudaBenchmark(ITestOutputHelper output)
{
    private const int N = 4, Hidden = 2048, Stream = N * Hidden, Rank = 256, Sets = 16, Replays = 50;

    [Fact]
    public void GatedRead_DeviceMicroseconds()
    {
        if (!DeviceProbe.CudaReady) { output.WriteLine($"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure})."); return; }
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        Random rng = new(4);
        List<Tensor> keep = [];
        Tensor Keep(Tensor t) { keep.Add(t); return t; }
        try
        {
            Tensor x = Keep(HostMath.Tensor(Fill(rng, Stream, 1f), 1, N, Hidden));
            Tensor norm = Keep(HostMath.Tensor(Fill(rng, Stream, 0.1f), Stream));
            Tensor sub = Keep(HostMath.Tensor(Fill(rng, Hidden, 1f), 1, Hidden));
            Tensor[] down = new Tensor[Sets], up = new Tensor[Sets], inject = new Tensor[Sets], merged = new Tensor[Sets];
            for (int s = 0; s < Sets; s++)
            {
                down[s] = Keep(Q8(rng, Rank, Stream));
                inject[s] = Keep(Q8(rng, N, Stream));
                up[s] = Keep(Q8(rng, Stream, Rank));
                merged[s] = Keep(Q8(rng, Rank + N, Stream));
            }
            Tensor xRow = Keep(HostMath.Tensor(Fill(rng, Stream, 1f), 1, Stream));
            Tensor low = Keep(HostMath.Tensor(Fill(rng, Rank, 1f), 1, Rank));
            // The write's inject rows are uploaded once, before any capture: a host tensor filled and copied inside the captured
            // region would be a pageable host-to-device copy during capture, which the capture contract forbids.
            float[] halves = new float[N];
            Array.Fill(halves, 0.5f);
            Tensor writeInject = Keep(HostMath.Tensor(halves, 1, N));
            be.PreloadWeights([x, norm, sub, xRow, low, writeInject, .. down, .. up, .. inject, .. merged]);
            // Every output is allocated before any capture: a device allocation inside the captured work invalidated a capture in an earlier
            // run, before the outputs were allocated up front. The captured work is then only the kernels.
            Tensor[] mixed = new Tensor[Sets], inj = new Tensor[Sets], y = new Tensor[Sets], a = new Tensor[Sets], b = new Tensor[Sets];
            for (int s = 0; s < Sets; s++)
            {
                mixed[s] = Keep(new(new TensorShape(1, Hidden), DType.F32));
                inj[s] = Keep(new(new TensorShape(1, N), DType.F32));
                y[s] = Keep(new(new TensorShape(1, N, Hidden), DType.F32));
                a[s] = Keep(new(new TensorShape(1, Rank + N), DType.F32));
                b[s] = Keep(new(new TensorShape(1, Stream), DType.F32));
            }
            void Read()
            {
                for (int s = 0; s < Sets; s++) be.HcGatedRead(mixed[s], inj[s], x, norm, down[s], up[s], inject[s], 1e-6f);
            }
            void Write()
            {
                for (int s = 0; s < Sets; s++) be.HcGatedWrite(y[s], x, sub, writeInject);
            }
            void Dense()
            {
                for (int s = 0; s < Sets; s++)
                {
                    be.Linear(a[s], xRow, merged[s], null);
                    be.Linear(b[s], low, up[s], null);
                }
            }
            foreach ((string name, Action work) in new[] { ("HcGatedRead Q8_0", (Action)Read), ("HcGatedWrite", Write),
                ("dense GEMVs, same bytes", Dense) })
            {
                work();
                be.Sync();
                object graph = be.CaptureGraph(work) ?? throw new NotSupportedException("the backend did not capture");
                try
                {
                    List<double> us = [];
                    for (int round = 0; round < 5; round++)
                    {
                        for (int i = 0; i < 10; i++) be.LaunchGraph(graph);
                        be.Sync();
                        Stopwatch clock = Stopwatch.StartNew();
                        for (int i = 0; i < Replays; i++) be.LaunchGraph(graph);
                        be.Sync();
                        us.Add(clock.Elapsed.TotalMicroseconds / (Replays * Sets));
                    }
                    us.Sort();
                    output.WriteLine($"replay {name}: min {us[0]:F1} median {us[2]:F1} us per call");
                }
                finally
                {
                    be.DisposeGraph(graph);
                }
            }
        }
        finally
        {
            foreach (Tensor t in keep) t.Dispose();
        }
    }

    private static unsafe Tensor Q8(Random rng, int rows, int cols)
    {
        float[] values = Fill(rng, rows * cols, 0.05f);
        Tensor t = new(new TensorShape(rows, cols), DType.Q8_0);
        fixed (float* src = values) GgufCodecRegistry.Get(DType.Q8_0).QuantizeFromF32(src, (byte*)t.DataPointer, values.Length);
        return t;
    }

    private static float[] Fill(Random rng, int count, float scale)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return values;
    }
}
