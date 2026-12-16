using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Microseconds per call of each op of a Qwen4-35B-A3B decode step at the real shapes and the qwen4exp GGUF's weight types, warm on
/// one CUDA device: the eager call (host work and launches included) and, where the op captures, its replay from a CUDA graph (the device
/// time alone). A measurement, not a gate; prints only. Run with nothing else on the card.</summary>
[Trait("Category", "GpuBenchmark")]
public sealed class Qwen4DecodeOpsCudaBenchmark(ITestOutputHelper output)
{
    private const int Hidden = 2048, Groups = 4, Rank = 256, Stream = Groups * Hidden, Vocab = 248320;
    private const int Warmup = 50, Calls = 500;

    [Fact]
    public void DecodeOps_MicrosecondsPerCall()
    {
        if (!DeviceProbe.CudaReady) { output.WriteLine($"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure})."); return; }
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        Random rng = new(3);
        List<Tensor> keep = [];
        Tensor Q8(int rows, int cols) => Keep(Quantize(Fill(rng, rows * cols, 0.05f), rows, cols));
        Tensor F32(float[] values, params long[] shape) => Keep(HostMath.Tensor(values, shape));
        Tensor Keep(Tensor t) { keep.Add(t); return t; }
        try
        {
            Tensor x = F32(Fill(rng, Hidden, 1f), 1, Hidden);
            foreach ((string name, int rows, int cols) in new[] { ("q_proj Q8_0 [8192, 2048]", 8192, Hidden), ("k_proj Q8_0 [512, 2048]",
                512, Hidden),
                ("o_proj Q8_0 [2048, 4096]", Hidden, 4096), ("DeltaNet qk Q8_0 [4096, 2048]", 4096, Hidden),
                    ("DeltaNet v Q8_0 [4096, 2048]", 4096, Hidden),
                ("DeltaNet qkvz Q8_0 [12288, 2048]", 12288, Hidden), ("lm_head Q8_0 [248320, 2048]", Vocab, Hidden) })
            {
                Tensor w = Q8(rows, cols);
                Tensor input = cols == Hidden ? x : F32(Fill(rng, cols, 1f), 1, cols);
                be.PreloadWeights([w, input]);
                Measure(cuda, name, () => Fresh(new TensorShape(1, rows), y => be.Linear(y, input, w, null)));
            }
            Tensor alpha = F32(Fill(rng, 32 * Hidden, 0.05f), 32, Hidden);
            be.PreloadWeights([alpha]);
            Measure(cuda, "DeltaNet alpha F32 [32, 2048]", () => Fresh(new TensorShape(1, 32), y => be.Linear(y, x, alpha, null)));

            // The gated residual read, F32 (the trunk's decode before) and Q8_0 projections, and the write.
            Tensor stream = F32(Fill(rng, Stream, 1f), 1, Groups, Hidden);
            Tensor norm = F32(Fill(rng, Stream, 0.1f).Select(static v => 1f + v).ToArray(), Stream);
            Tensor downQ = Q8(Rank, Stream), upQ = Q8(Stream, Rank), injQ = Q8(Groups, Stream);
            Tensor downF = F32(Dequantize(downQ), Rank, Stream), upF = F32(Dequantize(upQ), Stream, Rank), injF = F32(Dequantize(injQ),
                Groups, Stream);
            be.PreloadWeights([stream, norm, downQ, upQ, injQ, downF, upF, injF]);
            foreach ((string name, Tensor d, Tensor u, Tensor i) in new[] { ("HcGatedRead F32", downF, upF, injF), ("HcGatedRead Q8_0",
                downQ, upQ, injQ) })
            {
                Measure(cuda, name, () =>
                {
                    using Tensor mixed = new(new TensorShape(1, Hidden), DType.F32);
                    using Tensor inject = new(new TensorShape(1, Groups), DType.F32);
                    be.HcGatedRead(mixed, inject, stream, norm, d, u, i, 1e-6f);
                });
            }
            Tensor sub = F32(Fill(rng, Hidden, 1f), 1, Hidden), injectRow = F32(Fill(rng, Groups, 1f), 1, Groups);
            Measure(cuda, "HcGatedWrite", () => Fresh(new TensorShape(1, Groups, Hidden), y => be.HcGatedWrite(y, stream, sub, injectRow)));

            // The Gated DeltaNet step: the fused op against the concatenation, conv and scan it replaces.
            const int Hk = 16, Hv = 32, dk = 128, dv = 128, K = 4, convDim = 2 * Hk * dk + Hv * dv;
            Tensor qk = F32(Fill(rng, 2 * Hk * dk, 1f), 1, 2 * Hk * dk), v = F32(Fill(rng, Hv * dv, 1f), 1, Hv * dv), z = F32(Fill(rng,
                Hv * dv, 1f), 1, Hv * dv);
            Tensor a = F32(Fill(rng, Hv, 1f), 1, Hv), bt = F32(Fill(rng, Hv, 1f), 1, Hv);
            Tensor convW = F32(Fill(rng, convDim * K, 0.3f), convDim, K), dt = F32(Fill(rng, Hv, 1f), Hv);
            Tensor ssmA = F32(Fill(rng, Hv, 1f).Select(static f => -1f - MathF.Abs(f)).ToArray(), Hv), normW = F32(Fill(rng, dv, 1f), dv);
            Tensor state = F32(Fill(rng, Hv * dv * dk, 0.01f), Hv, dv, dk), history = F32(Fill(rng, (K - 1) * convDim, 1f), K - 1, convDim);
            be.PreloadWeights([sub, injectRow, qk, v, z, a, bt, convW, dt, ssmA, normW]);
            Measure(cuda, "SsmGatedDeltaStep (fused)", () => Fresh(new TensorShape(1, Hv * dv), y => be.SsmGatedDeltaStep(y, state,
                history, qk, v, z, a, bt,
                convW, dt, ssmA, normW, K, Hk, dk, Hv, dv, 1e-6f, 0.088f, 1e-6f, sigmoidGate: true)));
            Measure(cuda, "SsmGatedDeltaStep (composed ops)", () => Fresh(new TensorShape(1, Hv * dv),
                y => IBackend.ComposeSsmGatedDeltaStep(be, y, state,
                history, qk, v, z, a, bt, convW, dt, ssmA, normW, K, Hk, dk, Hv, dv, 1e-6f, 0.088f, 1e-6f, sigmoidGate: true)));

            // Decode attention over the cache, 16 query heads over 2 key heads of 256.
            foreach (int keys in new[] { 512, 2048, 8192 })
            {
                Tensor kc = F32(Fill(rng, 2 * keys * 256, 1f), 1, 2, keys, 256), vc = F32(Fill(rng, 2 * keys * 256, 1f), 1, 2, keys, 256);
                Tensor q = F32(Fill(rng, 16 * 256, 1f), 1, 16, 1, 256);
                be.PreloadWeights([kc, vc, q]);
                Measure(cuda, $"Attention decode, {keys} keys", () => Fresh(new TensorShape(1, 1, 16 * 256), ctx =>
                    be.Attention(AttentionCall.FromDecodeWithLengths(ctx, q, kc, vc, [keys], causal: true, 1f / 16f))));
                // The short-context step's call: the length and query offset come from a device position buffer.
                ulong pos = be.AllocDevicePos();
                try
                {
                    be.WriteDevicePos(pos, keys, keys - 1);
                    Measure(cuda, $"Attention decode (device position), {keys} keys", () => Fresh(new TensorShape(1, 16, 1, 256), ctx =>
                        be.Attention(AttentionCall.FromFlashAttentionDev(ctx, q, kc, vc, keys, causal: true, qOffset: keys - 1, 1f / 16f, pos,
                            softcap: 0f, slidingWindow: 0))));
                }
                finally
                {
                    be.FreeDevicePos(pos);
                }
            }
        }
        finally
        {
            foreach (Tensor t in keep) t.Dispose();
        }
    }

    /// <summary>Prints the eager time per call and, when the call captures into a graph, the replay time per call.</summary>
    private void Measure(CudaBackend cuda, string name, Action call)
    {
        IBackend be = cuda;
        for (int i = 0; i < Warmup; i++) call();
        be.Sync();
        Stopwatch clock = Stopwatch.StartNew();
        for (int i = 0; i < Calls; i++) call();
        be.Sync();
        double eager = clock.Elapsed.TotalMicroseconds / Calls;
        string replay = "-";
        try
        {
            object graph = be.CaptureGraph(call) ?? throw new NotSupportedException("the backend did not capture");
            try
            {
                for (int i = 0; i < Warmup; i++) be.LaunchGraph(graph);
                be.Sync();
                clock.Restart();
                for (int i = 0; i < Calls; i++) be.LaunchGraph(graph);
                be.Sync();
                replay = $"{clock.Elapsed.TotalMicroseconds / Calls:F1}";
            }
            finally
            {
                be.DisposeGraph(graph);
            }
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            replay = $"no capture ({ex.GetType().Name})";
        }
        output.WriteLine($"{name,-40} eager {eager,8:F1} us   graph {replay} us");
    }

    private static void Fresh(TensorShape shape, Action<Tensor> op)
    {
        using Tensor t = new(shape, DType.F32);
        op(t);
    }

    private static unsafe Tensor Quantize(float[] values, int rows, int cols)
    {
        Tensor packed = new(new TensorShape(rows, cols), DType.Q8_0);
        fixed (float* src = values) GgufCodecRegistry.Get(DType.Q8_0).QuantizeFromF32(src, (byte*)packed.DataPointer, values.Length);
        return packed;
    }

    private static unsafe float[] Dequantize(Tensor packed)
    {
        float[] values = new float[packed.ElementCount];
        fixed (float* dst = values) GgufCodecRegistry.Get(DType.Q8_0).DequantizeToF32((byte*)packed.DataPointer, dst, values.Length);
        return values;
    }

    private static float[] Fill(Random rng, int count, float scale)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return values;
    }
}
