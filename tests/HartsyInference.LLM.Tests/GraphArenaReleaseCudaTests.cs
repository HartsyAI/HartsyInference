using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Tests.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>Graphs captured, replayed and released one after another on one CUDA backend, each leaving its output bound inside its arena as a
/// step segment does: after every release the backend holds the activations, cached buffers, arena records and pool bytes it held before,
/// and the output a caller still holds reads back what the replay wrote. Tolerance, fixed before the run: the counts exactly, the pool
/// within 1 MiB over 40 rounds (a leaked arena is 32 MiB). Skipped when CUDA is absent.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(ProcessPoolCollection.Name)]
public sealed class GraphArenaReleaseCudaTests
{
    private const int Width = 4096, Rounds = 40;

    [CudaFact]
    public void CapturedGraphs_ReleasedOneAfterAnother_LeaveNothingInTheirArenas()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        float[] values = [.. Enumerable.Range(0, Width).Select(static i => i * 0.25f)];
        using Tensor input = HostMath.Tensor(values, 1, Width);
        be.PreloadWeights([input]);
        GpuTransferHelper.State state = cuda.TransferState;
        void Round()
        {
            Tensor? output = null;
            object? graph = be.CaptureGraph(() =>
            {
                output = new Tensor(new TensorShape(1, Width), DType.F32);
                be.Scale(output, input, 2f);
            });
            Assert.NotNull(graph);
            be.LaunchGraph(graph!);
            be.DisposeGraph(graph!);
            // The released graph's output is still the caller's: it reads back what the launch wrote, not a freed address.
            using (output!)
            {
                ReadOnlySpan<float> got = output!.AsReadOnlySpan<float>();
                for (int i = 0; i < Width; i++) Assert.Equal(values[i] * 2f, got[i]);
            }
        }

        Round();
        be.Sync();
        int activations = state.ActivationCount, cached = state.CachedBufferCount, arenaAddresses = state.ArenaBuffers.Count;
        long pool = be.GetDeviceMemoryUsage().PoolUsedBytes;
        for (int i = 0; i < Rounds; i++) Round();
        be.Sync();

        Assert.Equal(activations, state.ActivationCount);
        Assert.Equal(cached, state.CachedBufferCount);
        Assert.Equal(arenaAddresses, state.ArenaBuffers.Count);
        Assert.Empty(state.LiveArenas);
        long grown = be.GetDeviceMemoryUsage().PoolUsedBytes - pool;
        Assert.True(grown < 1L << 20, $"the pool holds {grown >> 10} KiB more after {Rounds} released graphs");
    }
}
