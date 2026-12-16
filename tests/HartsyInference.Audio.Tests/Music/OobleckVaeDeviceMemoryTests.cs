using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>Disposing an <see cref="OobleckVae"/> gives back the device memory repeated decodes pinned.</summary>
public sealed class OobleckVaeDeviceMemoryTests
{
    /// <summary>Runs a tiny op, whose start sweeps the buffers a freed tensor left parked, waits for the device, then reads this backend's own
    /// weight bytes. The driver's free memory moves in whole pool chunks and hides a tiny model.</summary>
    private static long WeightBytesAfterSweep(CudaBackend cuda)
    {
        using Tensor a = new(new TensorShape(8), DType.F32), b = new(new TensorShape(8), DType.F32), sum = new(new TensorShape(8), DType.F32);
        cuda.Add(sum, a, b);
        cuda.Sync();
        return cuda.GetDeviceMemoryUsage().WeightBytes;
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void DisposingTheVaeReturnsItsDeviceBytesOnCuda()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        Dictionary<string, Tensor> weights = TinyOobleck.Weights(DType.BF16, channels: 256);
        long before = WeightBytesAfterSweep(cuda);

        long held;
        long owned;
        OobleckVae vae = new(TinyOobleck.ConfigWith(256));
        try
        {
            vae.LoadWeights(weights);
            owned = vae.OwnedTensors.OfType<Tensor>().Select(t => t.DType.ComputeByteCount(t.ElementCount)).Where(bytes => bytes >= 1 << 20).Sum();
            // Nobody preloads YuE2's VAE: the backend keeps a tensor of 1 MB or more on its second upload, until the tensor is disposed.
            using (Tensor latent = TinyOobleck.Latent(8))
            {
                for (int i = 0; i < 3; i++)
                {
                    using Tensor pcm = vae.Decode(cuda, latent);
                    cuda.Sync();
                }
            }
            held = WeightBytesAfterSweep(cuda);
        }
        finally
        {
            vae.Dispose();
            TinyOobleck.DisposeAll(weights);
        }
        long after = WeightBytesAfterSweep(cuda);

        string figures = $"owned {owned}, weights {before} / {held} / {after} (before / held / after)";
        Assert.True(owned > 1 << 20 && held - before >= owned, $"the decodes did not pin the VAE's own tensors: {figures}");
        Assert.True(after - before < owned / 8, $"weight bytes were still held after the VAE was disposed: {figures}");
    }
}
