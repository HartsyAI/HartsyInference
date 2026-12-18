using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>What the 1.3B model's pixel head costs on the card for a 21-frame 480x832 clip: its memory by the size of its chunks, and
/// the time of each layer. Random weights: the shapes decide both.</summary>
[Collection(DeviceMemoryCollection.Name)]
public sealed class ConvPixelHeadCostTests(ITestOutputHelper output)
{
    private const int Width = 1536, Frames = 21, Height = 30, Columns = 52;
    private static readonly int[] _widths = [512, 256, 128, 64];

    [CudaDeviceFact]
    [Trait("Category", "GpuBenchmark")]
    public void TimeByLayer()
    {
        const int Chunk = 3, Passes = Frames / Chunk;
        using CudaBackend backend = GpuDevices.OpenCuda();
        List<Tensor> owned = [];
        try
        {
            ConvPixelHeadWeights weights = Weights(owned);
            int height = Height, columns = Columns;
            foreach (ConvPixelUpBlockWeights block in weights.UpBlocks)
            {
                (int inner, int mid) = ((int)block.TransposeWeight.Shape[0], (int)block.TransposeWeight.Shape[1]);
                using Tensor input = OnDevice(backend, Chunk, inner, height, columns);
                backend.PreloadWeights([block.TransposeWeight, block.TransposeBias!]);
                Report($"up {inner}, {height}x{columns}: direct loop", () =>
                {
                    using Tensor output = new(new TensorShape(Chunk, mid, 2 * height, 2 * columns), DType.F32);
                    backend.ConvTranspose2d(output, input, block.TransposeWeight, block.TransposeBias, 2, 2, 0, 0);
                });
                backend.FreeWeights([block.TransposeWeight, block.TransposeBias!]);
                using (SubpixelConvTranspose2d up = new(block.TransposeWeight, block.TransposeBias, 2, 2, 0, 0))
                {
                    backend.PreloadWeights([.. up.EnumerateWeights()]);
                    Report($"up {inner}, {height}x{columns}: plain convolution", () => up.Forward(backend, input).Dispose());
                    backend.FreeWeights([.. up.EnumerateWeights()]);
                }
                (height, columns) = (2 * height, 2 * columns);
                foreach (DType dtype in (DType[])[DType.F32, DType.BF16])
                {
                    using Tensor wide = OnDevice(backend, 1, mid, Chunk, height, columns), features = new(wide.Shape, dtype);
                    if (dtype == DType.BF16) ((IBackend)backend).CastToBf16(features, wide);
                    else backend.Scale(features, wide, 1f);
                    using CausalConv3d conv = new(block.ConvWeight, block.ConvBias, padT: 1, padH: 1, padW: 1, computeDtype: dtype);
                    Report($"3x3x3 {mid} to {conv.OutChannels}, {height}x{columns}, {dtype.Name}", () => conv.Forward(backend, features).Dispose());
                    backend.FreeWeights([.. conv.EnumerateWeights()]);
                }
            }
            Tensor hidden = Own(owned, Frames * Height * Columns, Width), embedding = Own(owned, 1, Width);
            using ConvPixelHead head = new(Width, weights) { FramesPerChunk = Chunk };
            backend.PreloadWeights([.. head.EnumerateWeights(), hidden, embedding]);
            Report("the whole head, 21 frames", () => head.Forward(backend, hidden, embedding, (Frames, Height, Columns)).Dispose(), 1);
        }
        finally
        {
            owned.ForEach(tensor => tensor.Dispose());
        }

        // Milliseconds for a whole clip: the layer's time for one chunk, times the chunks.
        void Report(string name, Action run, int passes = Passes)
        {
            for (int i = 0; i < 3; i++) run();
            backend.Sync();
            List<double> times = [];
            for (int i = 0; i < 5; i++)
            {
                long start = Stopwatch.GetTimestamp();
                run();
                backend.Sync();
                times.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds * passes);
            }
            times.Sort();
            output.WriteLine($"{name}: {times[2]:F0} ms a clip ({times[0]:F0} to {times[4]:F0})");
        }
    }

    private static Tensor OnDevice(IBackend backend, params long[] dims)
    {
        List<Tensor> host = [];
        using Tensor values = Own(host, dims);
        Tensor result = new(values.Shape, DType.F32);
        backend.Scale(result, values, 1f);
        backend.Sync();
        return result;
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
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
