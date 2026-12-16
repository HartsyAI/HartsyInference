using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>What the 1.3B model's pixel head needs on the card for a 21-frame 480x832 clip, by the size of its chunks. Random weights:
/// the shapes decide the memory.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(DeviceMemoryCollection.Name)]
public sealed class ConvPixelHeadMemoryTests(ITestOutputHelper output)
{
    private const int Width = 1536, Frames = 21, Height = 30, Columns = 52;
    private static readonly int[] _widths = [512, 256, 128, 64];

    [CudaDeviceFact]
    public void SmallerChunksNeedLessMemory()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        List<Tensor> owned = [];
        try
        {
            ConvPixelHeadWeights weights = Weights(owned);
            Tensor hidden = Own(owned, Frames * Height * Columns, Width), embedding = Own(owned, 1, Width);
            Dictionary<int, double> peaks = [];
            foreach (int chunk in (int[])[1, 3, 6])
            {
                using ConvPixelHead head = new(Width, weights) { FramesPerChunk = chunk };
                List<Tensor> loaded = [.. head.EnumerateWeights(), hidden, embedding];
                backend.PreloadWeights(loaded);
                // The first render settles how each convolution holds its weights.
                head.Forward(backend, hidden, embedding, (Frames, Height, Columns)).Dispose();
                // Preloaded tensors are not in the stream-ordered pool, so the pool shows the render alone.
                long before = backend.GetMemPoolUsage().UsedBytes;
                backend.GetMemPoolHighWater(reset: true);
                using (Tensor pixels = head.Forward(backend, hidden, embedding, (Frames, Height, Columns))) _ = pixels.AsReadOnlySpan<float>();
                peaks[chunk] = (backend.GetMemPoolHighWater(reset: false).UsedHighBytes - before) / (double)(1L << 30);
                output.WriteLine($"{chunk} frames a chunk: {peaks[chunk]:F2} GiB above the preloaded weights and tokens");
                backend.FreeWeights([.. loaded.Union(head.EnumerateWeights())]);
            }
            Assert.True(peaks[1] < peaks[3] && peaks[3] < peaks[6], "a smaller chunk did not need less memory");
        }
        finally
        {
            owned.ForEach(tensor => tensor.Dispose());
        }
    }

    private static ConvPixelHeadWeights Weights(List<Tensor> owned)
    {
        List<ConvPixelUpBlockWeights> blocks = [];
        int channels = Width;
        foreach (int width in _widths)
        {
            blocks.Add(new ConvPixelUpBlockWeights(Own(owned, channels, channels, 2, 2), Own(owned, channels),
                Own(owned, width, channels, 3, 3, 3), Own(owned, width)));
            channels = width;
        }
        return new ConvPixelHeadWeights(Own(owned, Width, Width, 3, 1, 1), Own(owned, Width), blocks, Own(owned, 3, channels, 3, 1, 1), Own(owned, 3));
    }

    private static Tensor Own(List<Tensor> owned, params long[] dims)
    {
        Tensor tensor = new(new TensorShape(dims), DType.F32);
        owned.Add(tensor);
        Random random = new(owned.Count);
        Span<float> values = tensor.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = (random.NextSingle() - 0.5f) * 0.01f;
        return tensor;
    }
}
