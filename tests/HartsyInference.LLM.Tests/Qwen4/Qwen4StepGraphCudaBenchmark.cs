using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Whether the device part of a Qwen4 decode step captures into a CUDA graph, and what that saves: a real-shape trunk of Gated DeltaNet
/// layers (the file's weight types, experts resident) runs its layers and the final mixer read eagerly and as a replayed graph, from the same
/// state, and the two must agree bit for bit; then both are timed. Opt-in (<c>HARTSY_QWEN4_STEP_GRAPH=1</c>); prints the times.</summary>
[Trait("Category", "GpuBenchmark")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class Qwen4StepGraphCudaBenchmark(ITestOutputHelper output)
{
    private const int Layers = 8, Prompt = 20, Steps = 50;

    [Fact]
    public void DeltaNetTrunk_GraphReplay_MatchesEagerAndTimes()
    {
        if (Environment.GetEnvironmentVariable("HARTSY_QWEN4_STEP_GRAPH") != "1") return;
        bool[] linear = Enumerable.Repeat(true, Layers).ToArray();
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        IBackend be = backend;
        using Qwen4Model eager = Qwen4RealShapeModel.Build(backend, linear, fileTypes: true);
        using Qwen4Model graphed = Qwen4RealShapeModel.Build(backend, linear, fileTypes: true);
        int[] prompt = new int[Prompt];
        for (int i = 0; i < Prompt; i++) prompt[i] = (i * 37) % eager.Config.VocabSize;
        using Qwen4DecodeState se = eager.NewState(), sg = graphed.NewState();
        eager.Advance(se, prompt, null);
        graphed.Advance(sg, prompt, null);
        using Tensor x0Host = eager.EmbedStream([5]);
        using Tensor x0 = new(x0Host.Shape, DType.F32);
        be.Scale(x0, x0Host, 1f);

        // Warm-up: one eager step each, so every weight and buffer is resident before the capture.
        eager.TrunkStepForCapture(se, x0, 1).Dispose();
        graphed.TrunkStepForCapture(sg, x0, 1).Dispose();
        backend.Sync();

        Tensor? captured = null;
        object? graph = be.CaptureGraph(() => captured = graphed.TrunkStepForCapture(sg, x0, 1));
        Assert.NotNull(graph);
        try
        {
            for (int step = 0; step < 3; step++)
            {
                using Tensor want = eager.TrunkStepForCapture(se, x0, 1);
                be.LaunchGraph(graph!);
                backend.Sync();
                float[] a = want.AsReadOnlySpan<float>().ToArray();
                float[] b = ReadCaptured(backend, captured!);
                Assert.Equal(a, b);
            }
            Stopwatch clock = Stopwatch.StartNew();
            for (int i = 0; i < Steps; i++) eager.TrunkStepForCapture(se, x0, 1).Dispose();
            backend.Sync();
            double eagerUs = clock.Elapsed.TotalMilliseconds * 1000 / Steps;
            clock.Restart();
            for (int i = 0; i < Steps; i++) be.LaunchGraph(graph!);
            backend.Sync();
            double graphUs = clock.Elapsed.TotalMilliseconds * 1000 / Steps;
            output.WriteLine($"{Layers} Gated DeltaNet layers + MoE + gated residuals, T=1: eager {eagerUs:F1} us/step, graph replay {graphUs:F1} us/step");
        }
        finally
        {
            be.DisposeGraph(graph!);
        }
    }

    /// <summary>The captured output's current device contents (the graph writes them on every replay).</summary>
    private static float[] ReadCaptured(CudaBackend backend, Tensor captured)
    {
        Assert.True(GpuTransferHelper.TryGetCachedDevice(captured, out ulong ptr), "the captured output has no device buffer");
        float[] host = new float[captured.ElementCount];
        unsafe
        {
            fixed (float* h = host) CudaMemory.CopyDeviceToHost(h, ptr, (nuint)(host.Length * sizeof(float)));
        }
        return host;
    }
}
