using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The live device working set of the HunyuanVideo-1.5 VAE decode, from the engine's own accounting (<see cref="IBackend.GetDeviceMemoryUsage"/>: the stream-ordered pool's handed-out bytes
/// and reserved bytes, the weight and activation residency caches, and the card's used bytes), polled every 2 ms while a decode runs: the figures behind <c>MovieRollPipeline.DecodeLiveActivationMultiple</c>.
/// Environment: <c>MOVIEROLL_VAE_PATH</c> the released VAE; optional <c>MOVIEROLL_PEAK_SIZES</c> a comma list of <c>latentHeightxlatentWidth:chunk</c> (default <c>17x30:1,24x40:1,24x40:2</c>);
/// the latent is seeded noise of 3 latent frames. Prints one <c>VAE_PEAK</c> line per size. Skipped when the variable is unset or no CUDA device opens.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MovieRollVaeLivePeakTests(ITestOutputHelper output)
{
    [CudaRealWeightsFact("MOVIEROLL_VAE_PATH")]
    public void CudaDecodePeaks_ArePrintedFromTheEnginesOwnAccounting()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        using SafeTensorsLoader weights = new();
        weights.Load(Environment.GetEnvironmentVariable("MOVIEROLL_VAE_PATH")!);
        HunyuanVideo15VaeConfig config = HunyuanVideo15VaeConfig.Default;
        using HunyuanVideo15Vae vae = new(config);
        vae.LoadWeights(weights.GetAllTensors());
        long decoderWeights = 0;
        foreach (Tensor weight in vae.EnumerateWeights()) decoderWeights += weight.DType.ComputeByteCount(weight.ElementCount);
        output.WriteLine($"VAE_PEAK decoder weights {decoderWeights >> 20} MiB");
        const double Mib = 1 << 20;

        string sizes = Environment.GetEnvironmentVariable("MOVIEROLL_PEAK_SIZES") ?? "17x30:1,24x40:1,24x40:2";
        foreach (string entry in sizes.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            string[] parts = entry.Split(':');
            string[] grid = parts[0].Split('x');
            int latentHeight = int.Parse(grid[0]), latentWidth = int.Parse(grid[1]), chunk = int.Parse(parts[1]);
            using Tensor latent = TorchCompatibleNoise.Randn(new TensorShape([1L, config.LatentChannels, 3L, latentHeight, latentWidth]), 7);
            long perFrame = vae.LargestActivationBytesPerLatentFrame(latentHeight, latentWidth);

            backend.Sync();
            backend.TrimMemoryPool();
            DeviceMemoryUsage before = backend.GetDeviceMemoryUsage();
            long peakUsed = 0, peakReserved = 0, peakCard = 0, peakActivation = 0, peakWeight = 0;
            bool stop = false;
            Thread poller = new(() =>
            {
                while (!Volatile.Read(ref stop))
                {
                    try
                    {
                        DeviceMemoryUsage now = backend.GetDeviceMemoryUsage();
                        peakUsed = Math.Max(peakUsed, now.PoolUsedBytes);
                        peakReserved = Math.Max(peakReserved, now.PoolReservedBytes);
                        peakCard = Math.Max(peakCard, now.TotalBytes - now.FreeBytes);
                        peakActivation = Math.Max(peakActivation, now.ActivationBytes);
                        peakWeight = Math.Max(peakWeight, now.WeightBytes);
                    }
                    catch (Exception)
                    {
                        // A reading that cannot be taken is skipped.
                    }
                    Thread.Sleep(2);
                }
            });
            poller.Start();
            System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
            try
            {
                using Tensor unscaled = new(latent.Shape, DType.F32);
                backend.Scale(unscaled, latent, 1f / config.ScalingFactor);
                using Tensor decoded = vae.Decode(backend, unscaled, chunk);
                backend.Sync();
            }
            finally
            {
                Volatile.Write(ref stop, true);
                poller.Join();
            }
            output.WriteLine($"VAE_PEAK grid {latentHeight}x{latentWidth} ({latentWidth * 16}x{latentHeight * 16}) chunk {chunk}: decode {clock.Elapsed.TotalSeconds:F1} s; per-latent-frame largest activation {perFrame / Mib:F0} MiB; "
                + $"before: card used {(before.TotalBytes - before.FreeBytes) / Mib:F0}, pool used {before.PoolUsedBytes / Mib:F0}, reserved {before.PoolReservedBytes / Mib:F0}, weights {before.WeightBytes / Mib:F0} MiB; "
                + $"peak: card used {peakCard / Mib:F0}, pool used {peakUsed / Mib:F0}, pool reserved {peakReserved / Mib:F0}, weights {peakWeight / Mib:F0}, activations {peakActivation / Mib:F0} MiB; "
                + $"pool-used peak / (chunk x largest activation) = {peakUsed / (double)(perFrame * chunk):F1}; card-used rise / (chunk x largest) = {(peakCard - (before.TotalBytes - before.FreeBytes)) / (double)(perFrame * chunk):F1}");
        }
    }
}
