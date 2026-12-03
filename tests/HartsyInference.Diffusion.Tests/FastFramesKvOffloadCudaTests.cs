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
    private const int Layers = 5, Frames = 6, Tokens = 96, Width = 256;

    [CudaDeviceFact]
    public void TheF32RowsEachLayerReadsMatchTheResidentCache() => RowsMatch(f16Rows: false);

    [CudaDeviceFact]
    public void TheF16RowsEachLayerReadsMatchTheResidentCache() => RowsMatch(f16Rows: true);

    private static void RowsMatch(bool f16Rows)
    {
        using IBackend cuda = HartsyInference.Engine.BackendFactory.CreateCuda(0);
        Assert.NotNull(cuda.HostRowTransfer);
        DType storage = f16Rows ? DType.F16 : DType.F32;
        using FrameKvCache resident = new(cuda, Layers, Frames, storage: storage);
        using FrameKvCache offloaded = new(cuda, Layers, Frames, offload: true, storage: storage, pinnedBudgetBytes: long.MaxValue);
        for (int frame = 0; frame < Frames; frame++)
        {
            for (int pass = 0; pass < 2; pass++)
            {
                for (int layer = 0; layer < Layers; layer++)
                {
                    int seed = ((frame * 2 + pass) * Layers + layer) * 2;
                    KvPrefix expected = ((IKvPrefixRewrite)resident.RewriteFor(layer, frame)).Append(cuda, Slot(cuda, seed), Slot(cuda, seed + 1));
                    KvPrefix actual = ((IKvPrefixRewrite)offloaded.RewriteFor(layer, frame)).Append(cuda, Slot(cuda, seed), Slot(cuda, seed + 1));
                    Assert.Equal(expected.Tokens, actual.Tokens);
                    AssertSameRows(cuda, expected.Keys, actual.Keys, expected.Tokens, $"keys, frame {frame} pass {pass} layer {layer}");
                    AssertSameRows(cuda, expected.Values, actual.Values, expected.Tokens, $"values, frame {frame} pass {pass} layer {layer}");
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
        Assert.Equal(2L * Layers * Frames * Tokens * Width * storage.ComputeByteCount(1)
            + (f16Rows ? 2L * Layers * Tokens * Width * 4 : 0), offloaded.PinnedBytes);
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

    /// <summary>The leading rows of both buffers, copied in compute order on the device and then read back.</summary>
    private static void AssertSameRows(IBackend backend, Tensor expected, Tensor actual, int rows, string what)
    {
        using Tensor e = new(new TensorShape(rows, Width), expected.DType), a = new(new TensorShape(rows, Width), actual.DType);
        StridedCopies.SliceAxis(backend, e, expected, axis: 0, start: 0, length: rows);
        StridedCopies.SliceAxis(backend, a, actual, axis: 0, start: 0, length: rows);
        Assert.True(e.AsReadOnlySpan<byte>().SequenceEqual(a.AsReadOnlySpan<byte>()), $"{what}: the offloaded rows differ from the resident ones");
    }

    private static byte[] Host(Tensor tensor) => tensor.AsReadOnlySpan<byte>().ToArray();
}
