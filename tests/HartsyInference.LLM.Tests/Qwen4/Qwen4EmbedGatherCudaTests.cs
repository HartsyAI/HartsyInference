using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The device row gather of a Q8_0-packed embedding table (<see cref="IBackend.EmbedGatherDecodeStep"/>) against the host codec's
/// decode of the same row: bit for bit, since both compute the f16 block scale times the int8 value.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4EmbedGatherCudaTests
{
    [CudaFact]
    public unsafe void Q8_0Row_MatchesTheHostDecode()
    {
        const int Rows = 64, Hidden = 2048;
        Random rng = new(6);
        float[] values = new float[Rows * Hidden];
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() - 0.5);
        using Tensor table = new(new TensorShape(Rows, Hidden), DType.Q8_0);
        IGgufCodec codec = GgufCodecRegistry.Get(DType.Q8_0);
        fixed (float* v = values) codec.QuantizeFromF32(v, (byte*)table.DataPointer, values.Length);
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;
        ulong token = be.AllocDeviceTokenId();
        try
        {
            foreach (int id in (int[])[0, 17, Rows - 1])
            {
                float[] want = new float[Hidden];
                long rowBytes = (long)Hidden / 32 * 34;
                fixed (float* w = want) codec.DequantizeToF32((byte*)table.DataPointer + id * rowBytes, w, Hidden);
                be.WriteDeviceTokenId(token, id);
                using Tensor row = new(new TensorShape(1, 1, Hidden), DType.F32);
                be.EmbedGatherDecodeStep(row, table, token);
                Assert.Equal(want, row.AsReadOnlySpan<float>().ToArray());
            }
        }
        finally
        {
            be.FreeDeviceTokenId(token);
        }
    }

    /// <summary>The load-time check agrees with what the gather accepts: Q8_0 needs whole 32-value blocks per row.</summary>
    [CudaFact]
    public void CanGatherEmbedRow_MatchesTheGather()
    {
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        IBackend be = cuda;

        Assert.True(be.CanGatherEmbedRow(DType.Q8_0, 2048));
        Assert.False(be.CanGatherEmbedRow(DType.Q8_0, 2047));
        Assert.True(be.CanGatherEmbedRow(DType.BF16, 2047));
        Assert.False(be.CanGatherEmbedRow(DType.Q4_K, 2048));
    }
}
