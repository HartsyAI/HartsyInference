using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>Device microseconds of the fused MoE decode stage (<see cref="IBackend.MoeExpertsFused"/>, one token, top 8 of 256 experts plus the
/// shared expert) at the Qwen4-35B-A3B shape and the GGUF's type mixes, replayed from a CUDA graph over 16 different routings so the expert
/// weights come from DRAM, with the weight bytes each call reads and the bandwidth that implies. With <c>QWEN4_MOE_BITS</c> set, the outputs
/// are written there on the first run and compared bit for bit on later runs (a kernel change that keeps the arithmetic). A measurement, not a
/// gate.</summary>
[Trait("Category", "GpuBenchmark")]
[Collection(MoeKnobCollection.Name)]
public sealed class Qwen4MoeFusedCudaBenchmark(ITestOutputHelper output)
{
    private const int Hidden = 2048, Experts = 256, TopK = 8, Inter = 512, SharedInter = 512, Routings = 16, Replays = 50;

    [Theory]
    [InlineData("Q4_K", "Q5_K")]
    [InlineData("Q5_K", "Q6_K")]
    public void FusedStage_DeviceMicroseconds(string gateUp, string down)
    {
        if (!DeviceProbe.CudaReady) { output.WriteLine($"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure})."); return; }
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        DType gu = Type(gateUp), dn = Type(down);
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, TopK, Inter, SharedInter, gu, dn, DType.Q8_0, patterns: 64, seed: 9);
        layer.Load(cuda);
        Dictionary<string, Tensor> w = layer.Weights;
        string b = Qwen4MoeLayerFixture.Prefix + ".mlp.";
        Tensor[] gate = [.. Enumerable.Range(0, Experts).Select(e => w[$"{b}experts.{e}.gate_proj.weight"])];
        Tensor[] up = [.. Enumerable.Range(0, Experts).Select(e => w[$"{b}experts.{e}.up_proj.weight"])];
        Tensor[] dw = [.. Enumerable.Range(0, Experts).Select(e => w[$"{b}experts.{e}.down_proj.weight"])];
        MoeFusedExperts fused = new(gate, up, dw, w[b + "shared_expert.gate_proj.weight"], w[b + "shared_expert.up_proj.weight"],
            w[b + "shared_expert.down_proj.weight"], w[b + "shared_expert_gate.weight"], Gelu: false);

        Random rng = new(5);
        List<Tensor> inputs = [];
        try
        {
            Tensor[] xs = new Tensor[Routings], ids = new Tensor[Routings], wts = new Tensor[Routings], outs = new Tensor[Routings];
            for (int r = 0; r < Routings; r++)
            {
                xs[r] = Qwen4MoeLayerFixture.Input(1, Hidden, 100 + r);
                ids[r] = new Tensor(new TensorShape(1, TopK), DType.I32);
                int[] pick = [.. Enumerable.Range(0, Experts).OrderBy(_ => rng.Next()).Take(TopK)];
                pick.CopyTo(ids[r].AsSpan<int>());
                wts[r] = new Tensor(new TensorShape(1, TopK), DType.F32);
                for (int j = 0; j < TopK; j++) wts[r].AsSpan<float>()[j] = (float)(rng.NextDouble() + 0.1) / TopK;
                outs[r] = new Tensor(new TensorShape(1, 1, Hidden), DType.F32);
                inputs.AddRange([xs[r], ids[r], wts[r], outs[r]]);
            }
            be.PreloadWeights([.. xs, .. ids, .. wts]);
            foreach (Tensor o in outs) be.ResidentAllocateKv(o);
            void All()
            {
                for (int r = 0; r < Routings; r++) cuda.MoeExpertsFused(outs[r], xs[r], ids[r], wts[r], fused, TopK);
            }
            All();
            be.Sync();
            // The same weight bytes as dense GEMVs of the same row shapes (gate and up rows, down rows of K = 512, the shared rows), one
            // copy per routing so they also come from DRAM: the rate the GEMV kernels reach on these shapes, for the fused stage to be read against.
            Tensor[][] dense = [.. Enumerable.Range(0, Routings).Select(_ => new[]
            {
                Qwen4MoeLayerFixtureQuant(rng, 2 * TopK * Inter, Hidden, gu), Qwen4MoeLayerFixtureQuant(rng, TopK * Hidden, Inter, dn),
                Qwen4MoeLayerFixtureQuant(rng, 2 * SharedInter, Hidden, DType.Q8_0), Qwen4MoeLayerFixtureQuant(rng, Hidden, SharedInter, DType.Q8_0),
            })];
            Tensor aIn = Qwen4MoeLayerFixture.Input(1, Inter, 77);
            inputs.Add(aIn);
            inputs.AddRange(dense.SelectMany(static d => d));
            be.PreloadWeights([.. dense.SelectMany(static d => d), aIn]);
            void Dense()
            {
                for (int r = 0; r < Routings; r++)
                {
                    using Tensor y0 = new(new TensorShape(1, 2 * TopK * Inter), DType.F32), y1 = new(new TensorShape(1, TopK * Hidden), DType.F32);
                    using Tensor y2 = new(new TensorShape(1, 2 * SharedInter), DType.F32), y3 = new(new TensorShape(1, Hidden), DType.F32);
                    be.Linear(y0, xs[r], dense[r][0], null);
                    be.Linear(y1, aIn, dense[r][1], null);
                    be.Linear(y2, xs[r], dense[r][2], null);
                    be.Linear(y3, aIn, dense[r][3], null);
                }
            }
            Dense();
            be.Sync();
            object graph = be.CaptureGraph(All) ?? throw new NotSupportedException("the backend did not capture");
            object denseGraph = be.CaptureGraph(Dense) ?? throw new NotSupportedException("the backend did not capture");
            try
            {
                List<double> fusedUs = [], denseUs = [];
                for (int round = 0; round < 7; round++)
                {
                    fusedUs.Add(Replay(be, graph));
                    denseUs.Add(Replay(be, denseGraph));
                }
                long bytes = TopK * (2 * Tensor.ComputeByteSize(gate[0].Shape, gu) + Tensor.ComputeByteSize(dw[0].Shape, dn))
                    + 3 * Tensor.ComputeByteSize(new TensorShape(SharedInter, Hidden), DType.Q8_0);
                fusedUs.Sort();
                denseUs.Sort();
                output.WriteLine($"fused {gateUp}/{down}: min {fusedUs[0]:F1} median {fusedUs[3]:F1} us per call " +
                    $"({bytes / fusedUs[0] / 1e3:F0} GB/s at the min); "
                    + $"dense GEMVs of the same bytes: min {denseUs[0]:F1} median {denseUs[3]:F1} us ({bytes / denseUs[0] / 1e3:F0} GB/s); " +
                        $"{bytes / 1e6:F2} MB");
            }
            finally
            {
                be.DisposeGraph(graph);
                be.DisposeGraph(denseGraph);
            }
            CheckBits($"{gateUp}_{down}", [.. outs.Select(o =>
            {
                using Tensor copy = new(o.Shape, DType.F32);
                be.Scale(copy, o, 1f);
                return copy.AsReadOnlySpan<float>().ToArray();
            })]);
        }
        finally
        {
            foreach (Tensor t in inputs) t.Dispose();
        }
    }

    /// <summary>Microseconds per routing of one replay round of <paramref name="graph"/>.</summary>
    private static double Replay(IBackend be, object graph)
    {
        for (int i = 0; i < 10; i++) be.LaunchGraph(graph);
        be.Sync();
        Stopwatch clock = Stopwatch.StartNew();
        for (int i = 0; i < Replays; i++) be.LaunchGraph(graph);
        be.Sync();
        return clock.Elapsed.TotalMicroseconds / (Replays * Routings);
    }

    private static unsafe Tensor Qwen4MoeLayerFixtureQuant(Random rng, int rows, int cols, DType type)
    {
        float[] values = new float[(long)rows * cols];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 2 - 1) / MathF.Sqrt(cols);
        Tensor t = new(new TensorShape(rows, cols), type);
        fixed (float* src = values) HartsyInference.ModelAssets.Gguf.Codecs.GgufCodecRegistry.Get(type).QuantizeFromF32(src,
            (byte*)t.DataPointer, values.Length);
        return t;
    }

    private void CheckBits(string tag, float[][] outs)
    {
        if (Environment.GetEnvironmentVariable("QWEN4_MOE_BITS") is not { Length: > 0 } dir) return;
        string path = Path.Combine(dir, $"moe_fused_{tag}.bin");
        byte[] now = [.. outs.SelectMany(static o => System.Runtime.InteropServices.MemoryMarshal.AsBytes(o.AsSpan()).ToArray())];
        if (!File.Exists(path))
        {
            File.WriteAllBytes(path, now);
            output.WriteLine($"bits: wrote {path}");
            return;
        }
        byte[] before = File.ReadAllBytes(path);
        output.WriteLine(before.AsSpan().SequenceEqual(now) ? "bits: IDENTICAL to the recorded run" : "bits: DIFFERENT from the recorded run");
    }

    private static DType Type(string name) => name switch
    {
        "Q4_K" => DType.Q4_K,
        "Q5_K" => DType.Q5_K,
        "Q6_K" => DType.Q6_K,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such case type."),
    };
}
