using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Tests.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests;

/// <summary>Graphs captured, replayed and released one after another on one CUDA backend, each leaving its output bound inside its arena as a
/// step segment does, the outputs kept alive: after the releases no activation is bound inside a released arena, no arena address is
/// recorded, every output reads back what its replay wrote, and the pool's used and reserved bytes and the device's free bytes are where they
/// were. Tolerance, fixed before the run: the counts exactly, each byte figure within 8 MiB over 40 rounds (one leaked arena is 32 MiB).
/// Skipped when CUDA is absent.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(ProcessPoolCollection.Name)]
public sealed class GraphArenaReleaseCudaTests
{
    private const int Width = 4096, Rounds = 40;
    private const long Bound = 8L << 20;

    [CudaFact]
    public void CapturedGraphs_ReleasedOneAfterAnother_LeaveNothingInTheirArenas()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        float[] values = [.. Enumerable.Range(0, Width).Select(static i => i * 0.25f)];
        using Tensor input = HostMath.Tensor(values, 1, Width);
        be.PreloadWeights([input]);
        GpuTransferHelper.State state = cuda.TransferState;
        List<Tensor> outputs = [];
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
            outputs.Add(output!);
        }

        try
        {
            Round();
            be.Sync();
            int activations = state.ActivationCount, cached = state.CachedBufferCount;
            DeviceMemoryUsage before = be.GetDeviceMemoryUsage();
            for (int i = 0; i < Rounds; i++) Round();
            be.Sync();
            DeviceMemoryUsage after = be.GetDeviceMemoryUsage();

            // The outputs are still alive: none of them may stay bound inside its released arena.
            Assert.Equal(activations, state.ActivationCount);
            Assert.Equal(cached, state.CachedBufferCount);
            Assert.Empty(state.ArenaBuffers);
            Assert.Empty(state.LiveArenas);
            Assert.True(after.PoolUsedBytes - before.PoolUsedBytes < Bound,
                $"the pool uses {(after.PoolUsedBytes - before.PoolUsedBytes) >> 20} MiB more after {Rounds} released graphs");
            Assert.True(after.PoolReservedBytes - before.PoolReservedBytes < Bound,
                $"the pool reserves {(after.PoolReservedBytes - before.PoolReservedBytes) >> 20} MiB more after {Rounds} released graphs");
            Assert.True(before.FreeBytes - after.FreeBytes < Bound,
                $"the device has {(before.FreeBytes - after.FreeBytes) >> 20} MiB less free after {Rounds} released graphs");
            foreach (Tensor output in outputs)
            {
                ReadOnlySpan<float> got = output.AsReadOnlySpan<float>();
                for (int i = 0; i < Width; i++) Assert.Equal(values[i] * 2f, got[i]);
            }
        }
        finally
        {
            foreach (Tensor output in outputs) output.Dispose();
        }
    }
}
