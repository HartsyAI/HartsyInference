using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The offloaded cache on CUDA, page-locked with ahead uploads on the upload stream: what each layer's attention reads, copied out in
/// compute order right after the write (as the attention would read it), equals the resident cache's rows bit for bit over a rollout whose
/// layers rotate through the two device buffers, with F16 rows under F32 writes and with rows as written. A CUDA fact: without a device it is
/// reported as skipped.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class FastFramesKvOffloadCudaTests
{
    // Slots of 4 MB in F32: a layer's ahead upload (up to 56 MB at the last frame) takes milliseconds, far longer than the reads queued after it.
    private const int Layers = 5, Frames = 8, Tokens = 1024, Width = 1024;

    [CudaDeviceFact]
    public void TheF32RowsEachLayerReadsMatchTheResidentCache() => RowsMatch(f16Rows: false, pinnedBudget: long.MaxValue);

    [CudaDeviceFact]
    public void TheF16RowsEachLayerReadsMatchTheResidentCache() => RowsMatch(f16Rows: true, pinnedBudget: long.MaxValue);

    /// <summary>A budget for two layers' rows: those two upload ahead from page-locked memory, the other three in compute order from ordinary
    /// memory, in one rollout.</summary>
    [CudaDeviceFact]
    public void MixedPageLockedAndOrdinaryRowsMatchTheResidentCache() => RowsMatch(f16Rows: false, pinnedBudget: TwoLayerRowBytes(DType.F32));

    /// <summary>Keys and values of two layers' rows.</summary>
    private static long TwoLayerRowBytes(DType dtype) => 2L * 2 * Frames * Tokens * Width * dtype.ComputeByteCount(1);

    private static void RowsMatch(bool f16Rows, long pinnedBudget)
    {
        using IBackend cuda = HartsyInference.Engine.BackendFactory.CreateCuda(0);
        Assert.NotNull(cuda.HostRowTransfer);
        DType storage = f16Rows ? DType.F16 : DType.F32;
        using FrameKvCache resident = new(cuda, Layers, Frames, storage: storage);
        using FrameKvCache offloaded = new(cuda, Layers, Frames, offload: true, storage: storage, pinnedBudgetBytes: pinnedBudget);
        for (int frame = 0; frame < Frames; frame++)
        {
            for (int pass = 0; pass < 2; pass++)
            {
                // Slots made first, so the pass queues nothing but the cache's work and the reads; nothing is read back until the pass ends,
                // so an ahead upload still in flight when its layer's read is queued shows as different rows.
                Tensor[] slots = new Tensor[Layers * 4];
                for (int i = 0; i < slots.Length; i++)
                    slots[i] = Slot(cuda, ((frame * 2 + pass) * Layers + i / 4) * 2 + i % 2);
                cuda.Sync();
                List<(Tensor Expected, Tensor Actual, string What)> reads = [];
                for (int layer = 0; layer < Layers; layer++)
                {
                    KvPrefix expected = ((IKvPrefixRewrite)resident.RewriteFor(layer, frame)).Append(cuda, slots[layer * 4], slots[layer * 4 + 1]);
                    KvPrefix actual = ((IKvPrefixRewrite)offloaded.RewriteFor(layer, frame)).Append(cuda, slots[layer * 4 + 2], slots[layer * 4 + 3]);
                    Assert.Equal(expected.Tokens, actual.Tokens);
                    reads.Add((Leading(cuda, expected.Keys, expected.Tokens), Leading(cuda, actual.Keys, actual.Tokens), $"keys, frame {frame} pass {pass} layer {layer}"));
                    reads.Add((Leading(cuda, expected.Values, expected.Tokens), Leading(cuda, actual.Values, actual.Tokens), $"values, frame {frame} pass {pass} layer {layer}"));
                }
                foreach ((Tensor e, Tensor a, string what) in reads)
                {
                    using (e) using (a)
                        Assert.True(e.AsReadOnlySpan<byte>().SequenceEqual(a.AsReadOnlySpan<byte>()), $"{what}: the offloaded rows differ from the resident ones");
                }
            }
            for (int layer = 0; layer < Layers; layer++)
            {
                int seed = 100_000 + (frame * Layers + layer) * 2;
                resident.Set(layer, frame, Slot(cuda, seed), Slot(cuda, seed + 1));
                offloaded.Set(layer, frame, Slot(cuda, seed), Slot(cuda, seed + 1));
                // The refinement network reads the slot it is about to replace, as written.
                Assert.Equal(Host(resident.Keys(layer, frame)), Host(offloaded.Keys(layer, frame)));
            }
        }
        long everything = 2L * Layers * Frames * Tokens * Width * storage.ComputeByteCount(1) + (f16Rows ? 2L * Layers * Tokens * Width * 4 : 0);
        Assert.Equal(Math.Min(everything, pinnedBudget), offloaded.PinnedBytes);
    }

    /// <summary>A slot of random F32 keys or values, written by a device op so it is an activation like the attention's.</summary>
    private static Tensor Slot(IBackend backend, int seed)
    {
        Random random = new(seed);
        using Tensor host = new(new TensorShape(Tokens, Width), DType.F32);
        Span<float> values = host.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
            values[i] = (float)(random.NextDouble() * 8 - 4);
        Tensor slot = new(host.Shape, DType.F32);
        StridedCopies.SliceAxis(backend, slot, host, axis: 0, start: 0, length: Tokens);
        return slot;
    }

    /// <summary>The leading rows of a buffer, copied in compute order on the device, as the attention reads them; read back by the caller.</summary>
    private static Tensor Leading(IBackend backend, Tensor buffer, int rows)
    {
        Tensor copy = new(new TensorShape(rows, Width), buffer.DType);
        StridedCopies.SliceAxis(backend, copy, buffer, axis: 0, start: 0, length: rows);
        return copy;
    }

    private static byte[] Host(Tensor tensor) => tensor.AsReadOnlySpan<byte>().ToArray();
}
