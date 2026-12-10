using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Tests.Parity;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>How close the engine's one-token quantized matrix-vector product (the decode step's weight read) runs to the card's memory bandwidth, on the real SenseNova-Loop-9B
/// Q4_K_M (<c>SENSENOVA_LOOP_GGUF</c>): every distinct (type, shape) of a weight is uploaded, <c>Linear</c> is called with one token many times, and achieved GB/s is the weight's bytes
/// over the time per call. A measurement, not a gate; the peak to compare with is the card's (RTX 3060: 360 GB/s). Run under the GPU lock with nothing else on the card.</summary>
[Trait("Category", "GpuIntegration")]
[Trait("Category", "Integration")]
public sealed class SenseNovaLoopGemvBandwidthTests(ITestOutputHelper output)
{
    [RealWeightsFact("SENSENOVA_LOOP_GGUF")]
    public void QuantizedLinear_OneToken_AchievedBandwidth()
    {
        if (!DeviceProbe.CudaReady) { output.WriteLine($"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure}); benchmark did not run."); return; }
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen35Model model = Qwen35Model.Load(Environment.GetEnvironmentVariable("SENSENOVA_LOOP_GGUF")!);
        HashSet<(DType, long, long)> seen = [];
        foreach (Tensor weight in model.EnumerateWeights())
        {
            if (weight.Shape.Rank != 2 || !weight.DType.IsQuantized || weight.Shape[0] * weight.Shape[1] < 4_000_000) continue;
            if (!seen.Add((weight.DType, weight.Shape[0], weight.Shape[1]))) continue;
            long rows = weight.Shape[0], cols = weight.Shape[1];
            cuda.PreloadWeights([weight]);
            using Tensor x = new(new TensorShape(1, 1, (int)cols), DType.F32);
            x.AsSpan<float>().Fill(0.01f);
            using Tensor y = new(new TensorShape(1, 1, (int)rows), DType.F32);
            for (int i = 0; i < 30; i++) cuda.Linear(y, x, weight, null);
            cuda.Sync();
            const int Calls = 300;
            Stopwatch clock = Stopwatch.StartNew();
            for (int i = 0; i < Calls; i++) cuda.Linear(y, x, weight, null);
            cuda.Sync();
            double seconds = clock.Elapsed.TotalSeconds / Calls;
            long bytes = Tensor.ComputeByteSize(weight.Shape, weight.DType);
            output.WriteLine($"{weight.DType} [{rows} x {cols}] {bytes / 1e6:F1} MB: {seconds * 1e6:F0} us per call, {bytes / seconds / 1e9:F1} GB/s");
        }
        Assert.NotEmpty(seen);
    }
}
