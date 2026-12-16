using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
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

    // The capture's output does not land in an arena (the arena is off, or 8 MB against a 16 MB output, so it overflows) and becomes the
    // graph's own memory. Destroying a graph does not free that memory, so its release must: over 40 graphs captured, launched and released,
    // with the outputs kept alive, the device's free bytes (after a graph-memory trim) stay where they were (a leak would be 640 MB), and each
    // output reads back what its launch wrote. A graph that never launched never made the memory, and releasing it frees nothing.
    // Tolerance, fixed before the run: within 8 MiB.
    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void GraphMemoryOutsideTheArena_IsFreedWhenALaunchedGraphGoes_AndANeverLaunchedOneFreesNothing(bool arenaOverflows)
    {
        const int Large = 4 << 20;
        try
        {
            if (arenaOverflows) KnobStore.Set(EngineKnobs.GraphArenaMb, 8);
            else KnobStore.Set(EngineKnobs.GraphArena, false);
            using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
            IBackend be = cuda;
            float[] values = [.. Enumerable.Range(0, Large).Select(static i => (i % 1000) * 0.5f)];
            using Tensor input = HostMath.Tensor(values, 1, Large);
            be.PreloadWeights([input]);
            GpuTransferHelper.State state = cuda.TransferState;
            List<Tensor> outputs = [];
            (object Graph, Tensor Output) Capture()
            {
                Tensor? output = null;
                object? graph = be.CaptureGraph(() =>
                {
                    output = new Tensor(new TensorShape(1, Large), DType.F32);
                    be.Scale(output, input, 2f);
                });
                Assert.NotNull(graph);
                outputs.Add(output!);
                return (graph!, output!);
            }
            long Free()
            {
                be.Sync();
                CudaDriverApi.cuDeviceGraphMemTrim(0).ThrowOnError();
                return be.GetDeviceMemoryUsage().FreeBytes;
            }
            try
            {
                (object first, _) = Capture();
                be.LaunchGraph(first);
                be.DisposeGraph(first);
                long before = Free();
                for (int i = 0; i < Rounds; i++)
                {
                    (object graph, _) = Capture();
                    be.LaunchGraph(graph);
                    be.DisposeGraph(graph);
                }
                long afterLaunched = Free();
                for (int i = 0; i < 10; i++)
                {
                    (object graph, _) = Capture();
                    be.DisposeGraph(graph);
                }
                long afterNeverLaunched = Free();

                Assert.Empty(state.GraphAllocations);
                Assert.True(before - afterLaunched < Bound,
                    $"the device has {(before - afterLaunched) >> 20} MiB less free after {Rounds} released graphs");
                Assert.True(before - afterNeverLaunched < Bound,
                    $"the device has {(before - afterNeverLaunched) >> 20} MiB less free after the never-launched releases");
                for (int o = 0; o <= Rounds; o++)
                {
                    ReadOnlySpan<float> got = outputs[o].AsReadOnlySpan<float>();
                    for (int i = 0; i < Large; i += 4099) Assert.Equal(values[i] * 2f, got[i]);
                }
            }
            finally
            {
                foreach (Tensor output in outputs) output.Dispose();
            }
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.GraphArenaMb);
            KnobStore.Clear(EngineKnobs.GraphArena);
        }
    }

    // A capture whose decode row carries a Q8_1 sidecar (RmsNormEmitQ8) that is dropped inside the capture, with the sidecar outside any
    // arena: the arena off, an 8 MB arena filled before the row, or an arena whose allocation ran out of memory. The capture records the
    // sidecar's free, so the graph no longer owns those buffers: launching and releasing such graphs must free every buffer exactly once
    // (a second free throws from the release) and leave the device's free bytes where they were. Tolerance: within 8 MiB over 40 graphs.
    [CudaTheory]
    [InlineData("off")]
    [InlineData("overflow")]
    [InlineData("refused")]
    public void ASidecarDroppedInsideACaptureWithoutAnArena_IsFreedExactlyOnce(string arena)
    {
        const int Row = 4096, Filler = ((8 << 20) - 2048) / sizeof(float);
        try
        {
            if (arena == "off") KnobStore.Set(EngineKnobs.GraphArena, false);
            if (arena == "overflow") KnobStore.Set(EngineKnobs.GraphArenaMb, 8);
            GpuTransferHelper.ArenaRefusedForTests = arena == "refused";
            using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
            IBackend be = cuda;
            using Tensor row = HostMath.Tensor([.. Enumerable.Range(0, Row).Select(static i => (i % 97) * 0.01f)], 1, Row);
            using Tensor gain = HostMath.Tensor([.. Enumerable.Repeat(1f, Row)], Row);
            using Tensor fill = HostMath.Tensor(new float[Filler], 1, Filler);
            be.PreloadWeights([row, gain, fill]);
            List<Tensor> outputs = [];
            void Round()
            {
                Tensor? output = null, filled = null;
                object? graph = be.CaptureGraph(() =>
                {
                    // Fills an 8 MB arena, so what follows lands outside it.
                    filled = new Tensor(new TensorShape(1, Filler), DType.F32);
                    be.Scale(filled, fill, 1f);
                    using Tensor normed = new(new TensorShape(1, Row), DType.F32);
                    be.RmsNormEmitQ8(normed, row, gain, 1e-6f);
                    output = new Tensor(new TensorShape(1, Row), DType.F32);
                    be.Scale(output, normed, 2f);
                });
                Assert.NotNull(graph);
                outputs.Add(output!);
                outputs.Add(filled!);
                be.LaunchGraph(graph!);
                be.DisposeGraph(graph!);
            }
            long Free()
            {
                be.Sync();
                CudaDriverApi.cuDeviceGraphMemTrim(0).ThrowOnError();
                return be.GetDeviceMemoryUsage().FreeBytes;
            }
            try
            {
                Round();
                long before = Free();
                for (int i = 0; i < Rounds; i++) Round();
                long after = Free();
                Assert.Empty(cuda.TransferState.GraphAllocations);
                Assert.True(before - after < Bound, $"the device has {(before - after) >> 20} MiB less free after {Rounds} released graphs");
            }
            finally
            {
                foreach (Tensor output in outputs) output.Dispose();
            }
        }
        finally
        {
            GpuTransferHelper.ArenaRefusedForTests = false;
            KnobStore.Clear(EngineKnobs.GraphArenaMb);
            KnobStore.Clear(EngineKnobs.GraphArena);
        }
    }
}
