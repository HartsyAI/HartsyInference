using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Qwen4;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>A captured SSM delta step bakes the address of the persistent readout scratch. A later eager step with larger heads
/// grows that scratch; the graph's buffer must stay allocated until the graph is disposed, or the next replay writes into memory
/// the pool has handed to someone else. Only the buffers around the scratch are checked: the step updates its state in place, so a
/// replay is not comparable with an eager run of the same step.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(Qwen4StepGraphCollection.Name)]
public sealed class SsmDeltaScratchLeaseTests
{
    private const int Victims = 16;
    private const float Pattern = 12345.5f;

    private sealed record Step(int Hv, int Sv, int Sk, Tensor State, Tensor[] Inputs, Tensor NormW, Tensor DtBias, Tensor SsmA) : IDisposable
    {
        public void Dispose()
        {
            State.Dispose();
            foreach (Tensor input in Inputs) input.Dispose();
            NormW.Dispose();
            DtBias.Dispose();
            SsmA.Dispose();
        }

        public void Run(CudaBackend backend, Tensor output) =>
            backend.SsmDeltaStep(output, State, Inputs[0], Inputs[1], Inputs[2], Inputs[3], Inputs[4], Inputs[5], DtBias, SsmA, NormW,
                Hv, Sv, Sk, 1, 1e-6f);
    }

    [CudaFact]
    public void GrowthAfterACaptureKeepsTheGraphsScratchAndTouchesNoOtherBuffer()
    {
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        using Step small = Build(backend, hv: 2, sv: 16, sk: 16, seed: 1);
        using Step large = Build(backend, hv: 8, sv: 128, sk: 16, seed: 2);
        using Tensor warm = new(new TensorShape(1, small.Hv * small.Sv), DType.F32);
        small.Run(backend, warm);
        backend.Sync();
        long capturedBytes = backend.SsmDeltaScratchBytes;
        Assert.True(capturedBytes > 0, "the step took no scratch; the test does not reach the path it guards");

        Tensor? replayed = null;
        object graph = backend.CaptureGraph(() =>
        {
            replayed = new Tensor(new TensorShape(1, small.Hv * small.Sv), DType.F32);
            small.Run(backend, replayed);
        })!;
        List<Tensor> victims = [];
        try
        {
            using Tensor grown = new(new TensorShape(1, large.Hv * large.Sv), DType.F32);
            large.Run(backend, grown);
            Assert.True(backend.SsmDeltaScratchBytes > capturedBytes, "the larger step did not grow the scratch");
            Assert.Equal(capturedBytes, backend.SsmDeltaScratchRetainedBytes);
            // Buffers of the captured scratch's size, allocated right after the growth: the pool hands one the freed block if the
            // graph's scratch was freed.
            using Tensor source = new(new TensorShape((int)(capturedBytes / sizeof(float))), DType.F32);
            source.AsSpan<float>().Fill(Pattern);
            for (int i = 0; i < Victims; i++)
            {
                Tensor victim = new(source.Shape, DType.F32);
                backend.Scale(victim, source, 1f);
                victims.Add(victim);
            }
            backend.LaunchGraph(graph);
            backend.Sync();
            for (int i = 0; i < victims.Count; i++)
            {
                ReadOnlySpan<float> values = victims[i].AsReadOnlySpan<float>();
                for (int e = 0; e < values.Length; e++)
                    Assert.True(values[e] == Pattern, $"victim {i} element {e} is {values[e]}: the replay wrote into a buffer the growth freed");
            }
        }
        finally
        {
            foreach (Tensor victim in victims) victim.Dispose();
            backend.DisposeGraph(graph);
            replayed?.Dispose();
        }
        Assert.Equal(0, backend.SsmDeltaScratchRetainedBytes);
    }

    private static Step Build(CudaBackend backend, int hv, int sv, int sk, int seed)
    {
        Random random = new(seed);
        Tensor Rows(int cols) => Resident(backend, cols, random);
        Tensor[] inputs = [Rows(hv * sk), Rows(hv * sk), Rows(hv * sv), Rows(hv * sv), Rows(hv), Rows(hv)];
        Tensor state = Resident(backend, hv * sv * sk, random);
        return new Step(hv, sv, sk, state, inputs, Resident(backend, sv, random), Resident(backend, hv, random),
            Resident(backend, hv, random));
    }

    /// <summary>A device-resident F32 tensor: a capture cannot upload from the host, so it is an op's output.</summary>
    private static Tensor Resident(CudaBackend backend, int count, Random random)
    {
        using Tensor host = new(new TensorShape(1, count), DType.F32);
        Span<float> values = host.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (float)(random.NextDouble() - 0.5);
        Tensor resident = new(host.Shape, DType.F32);
        backend.Tanh(resident, host);
        return resident;
    }
}
