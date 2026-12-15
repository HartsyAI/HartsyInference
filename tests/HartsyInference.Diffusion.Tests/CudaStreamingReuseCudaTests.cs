using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Streamed weights reuse freed device memory: a block is uploaded, read by a GEMM on the compute stream, evicted (freed on that stream),
/// and the next upload allocates on the upload stream. The GEMM output must match the CPU on every round; a reuse that overtakes the reads
/// corrupts a block's values and shows as a mismatch on some rounds.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class CudaStreamingReuseCudaTests
{
    // Rows large enough that the GEMMs keep the compute stream behind the host while the next uploads are queued.
    private const int Blocks = 12, Size = 1024, Rows = 1024, Rounds = 40;

    [CudaDeviceFact]
    public void StreamedBlocksComputeTheSameAfterEvictionAndReuse()
    {
        Tensor[] host = new Tensor[Blocks];
        Tensor[] outputs = new Tensor[Blocks];
        Tensor? input = null;
        try
        {
            Random rng = new(31);
            for (int b = 0; b < Blocks; b++)
            {
                host[b] = new Tensor(new TensorShape(Size, Size), DType.F32);
                Span<float> values = host[b].AsSpan<float>();
                for (int i = 0; i < values.Length; i++)
                    values[i] = (float)(rng.NextDouble() * 2 - 1);
                outputs[b] = new Tensor(new TensorShape(Rows, Size), DType.F32);
            }
            input = new Tensor(new TensorShape(Rows, Size), DType.F32);
            Span<float> x = input.AsSpan<float>();
            for (int i = 0; i < x.Length; i++)
                x[i] = (float)(rng.NextDouble() * 2 - 1);

            float[][] expected = new float[Blocks][];
            using (CpuBackend cpu = new())
                for (int b = 0; b < Blocks; b++)
                {
                    cpu.Linear(outputs[b], input, host[b], null);
                    expected[b] = outputs[b].AsReadOnlySpan<float>().ToArray();
                }

            using CudaBackend backend = GpuDevices.OpenCuda();
            // Exact F32 GEMMs, so the comparison measures the streaming and not TF32 rounding of the GEMM.
            backend.HighPrecisionGemm = true;
            IStreamingWeightCache cache = backend.StreamingCache!;
            // The production setting: pinned staging makes the uploads genuinely async, so one can overtake a queued GEMM.
            backend.EnablePinnedWeightUploads = true;
            for (int round = 0; round < Rounds; round++)
            {
                // Every block of a round is queued before any output is read back, so a block's upload runs on the upload stream while the
                // previous block's GEMM and free are still pending on the compute stream. A host sync per block would hide the overlap.
                for (int b = 0; b < Blocks; b++)
                {
                    Tensor[] weights = [host[b]];
                    StreamingUploadToken token = cache.BeginUploadAsync(weights);
                    cache.AwaitWeights(token);
                    backend.Linear(outputs[b], input, host[b], null);
                    cache.EvictAsync(weights);
                }
                for (int b = 0; b < Blocks; b++)
                {
                    float[] got = outputs[b].AsReadOnlySpan<float>().ToArray();
                    Assert.True(RelativeRms(got, expected[b]) < 1e-5, $"round {round} block {b}: the streamed block computed different values");
                }
            }
        }
        finally
        {
            for (int b = 0; b < Blocks; b++)
            {
                outputs[b]?.Dispose();
                host[b]?.Dispose();
            }
            input?.Dispose();
        }
    }

    private static double RelativeRms(float[] actual, float[] expected)
    {
        double diff = 0, reference = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            diff += d * d;
            reference += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(diff / Math.Max(reference, 1e-30));
    }
}
