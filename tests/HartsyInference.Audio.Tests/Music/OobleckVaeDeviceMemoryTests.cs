using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>Disposing an <see cref="OobleckVae"/> gives back the device memory its decode pinned.</summary>
public sealed class OobleckVaeDeviceMemoryTests
{
    private const long Tolerance = 4L << 20;

    /// <summary>Runs a tiny op, whose start sweeps the buffers a freed tensor left parked, then waits for the device.</summary>
    private static long FreeAfterSweep(CudaBackend cuda)
    {
        using Tensor a = new(new TensorShape(8), DType.F32), b = new(new TensorShape(8), DType.F32), sum = new(new TensorShape(8), DType.F32);
        cuda.Add(sum, a, b);
        cuda.Sync();
        return cuda.FreeMemoryBytes();
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void DisposingTheVaeReturnsItsDeviceBytesOnCuda()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        Dictionary<string, Tensor> weights = TinyOobleck.Weights(DType.BF16, channels: 128);
        long before = FreeAfterSweep(cuda);

        long held;
        OobleckVae vae = new(TinyOobleck.ConfigWith(128));
        try
        {
            vae.LoadWeights(weights);
            using Tensor latent = TinyOobleck.Latent(8);
            using Tensor pcm = vae.Decode(cuda, latent);
            cuda.Sync();
            held = before - FreeAfterSweep(cuda);
        }
        finally
        {
            vae.Dispose();
        }
        long after = FreeAfterSweep(cuda);

        Assert.True(held > 4 * Tolerance, $"the decode held only {held} bytes, too few to tell a leak from noise");
        Assert.True(Math.Abs(before - after) <= Tolerance, $"{before - after} device bytes were still held after the VAE was disposed");
        TinyOobleck.DisposeAll(weights);
    }
}
