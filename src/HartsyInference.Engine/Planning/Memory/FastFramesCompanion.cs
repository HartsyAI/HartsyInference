using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.FastFrames;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>FastFrames companion loaders retain F32 copies even for F32 inputs. Their file views stay alive.</summary>
internal readonly record struct FastFramesCompanion(long Mapped, long Retained = 0, long Peak = 0)
{
    internal FastFramesPixelDecoderConfig? DecoderConfig { get; init; }

    internal static FastFramesCompanion Refiner(SafeTensorHeader header)
    {
        Dictionary<string, TensorShape> shapes = Shapes(header);
        if (!shapes.TryGetValue("stem_in.weight", out TensorShape stem) || stem.Rank != 2
            || stem[1] < WanConfigDetector.AttentionHeadDim || stem[1] % WanConfigDetector.AttentionHeadDim != 0)
            throw new InvalidDataException("FastFrames refiner has an invalid generator width.");
        int heads = checked((int)(stem[1] / WanConfigDetector.AttentionHeadDim));
        FastFramesKvRefinerConfig config = FastFramesKvRefiner.DetectConfigFromShapes(shapes, heads);
        IReadOnlyDictionary<string, long[]> expected = FastFramesKvRefiner.ExpectedShapes(config);
        const string grouped = "heads_grouped.gemms.0.";
        Copies copies = new(header);
        // ExpectedShapes lists the embedding, stem and then the keys of a single head in load order.
        foreach ((string name, long[] shape) in expected)
        {
            if (name.StartsWith(grouped, StringComparison.Ordinal)) continue;
            copies.Add(name, shape);
            if (name.StartsWith("heads_grouped.phi_proj.", StringComparison.Ordinal))
                copies.ZeroRow(config.HeadDim);
        }
        // The loader converts one slice at a time. Only the last head can peak since their sizes are identical.
        long before = copies.Retained;
        long stemPeak = copies.BeginHead();
        foreach ((string name, long[] shape) in expected)
        {
            if (name.StartsWith(grouped, StringComparison.Ordinal))
                copies.Add(name, shape, slices: config.Layers, reorder: name.EndsWith(".v_logscale", StringComparison.Ordinal));
        }
        long remaining = checked((copies.Retained - before) * (config.Layers - 1));
        return copies.Finish(remaining, stemPeak);
    }

    internal static FastFramesCompanion Decoder(SafeTensorHeader header)
    {
        Dictionary<string, TensorShape> shapes = Shapes(header);
        FastFramesPixelDecoderConfig config = FastFramesPixelDecoder.DetectConfigFromShapes(shapes);
        IReadOnlyDictionary<string, long[]> expected = FastFramesPixelDecoder.ExpectedShapes(config, shapes.ContainsKey("pixel_head.modulation"));
        Copies copies = new(header);
        if (config.HasBridge) copies.Add("bridge.weight", expected["bridge.weight"]);
        // The output rows are reordered before the convolutional blocks. The unsplit depthwise kernel
        // survives until the last pointwise bias of that same block has been copied.
        foreach ((string name, long[] shape) in expected)
        {
            if (name == "bridge.weight") continue;
            bool depthwise = name.EndsWith(".dw.weight", StringComparison.Ordinal);
            copies.Add(name, shape, reorder: depthwise || name.Contains("fc_out.", StringComparison.Ordinal));
            if (depthwise) copies.BlockScratch = checked(header.Tensors[name].Shape.ElementCount * sizeof(float));
            if (name.EndsWith(".pw2.bias", StringComparison.Ordinal)) copies.BlockScratch = 0;
        }
        return copies.Finish() with { DecoderConfig = config };
    }

    private static Dictionary<string, TensorShape> Shapes(SafeTensorHeader header) =>
        header.Tensors.ToDictionary(static t => t.Key, static t => t.Value.Shape, StringComparer.Ordinal);

    private sealed class Copies(SafeTensorHeader header)
    {
        private long _peak;
        internal long Retained { get; private set; }
        internal long BlockScratch { get; set; }

        internal void ZeroRow(int elements)
        {
            long bytes = checked((long)elements * sizeof(float));
            Retained = checked(Retained + bytes);
            _peak = Math.Max(_peak, checked(Retained + bytes));
        }

        internal void Add(string key, long[] shape, int slices = 1, bool reorder = false)
        {
            if (slices <= 0 || !header.Tensors.TryGetValue(key, out SafeTensorDescriptor? tensor)
                || tensor.Shape != new TensorShape(shape) || tensor.ByteLength != Tensor.ComputeByteSize(tensor.Shape, tensor.DType))
                throw new InvalidDataException($"Missing or inconsistent FastFrames tensor '{key}'.");
            if (tensor.DType != DType.F32 && tensor.DType != DType.F16 && tensor.DType != DType.BF16)
                throw new NotSupportedException($"FastFrames companion '{key}' has unprofiled type {tensor.DType.Name}.");
            long bytes = checked(tensor.Shape.ElementCount / slices * sizeof(float));
            Retained = checked(Retained + bytes);
            // CopyF32's cast is disposed before row reordering starts.
            long temporary = tensor.DType == DType.F32 && !reorder ? 0 : bytes;
            _peak = Math.Max(_peak, checked(Retained + temporary + BlockScratch));
        }

        internal long BeginHead()
        {
            long stemPeak = _peak;
            _peak = Retained;
            return stemPeak;
        }

        internal FastFramesCompanion Finish(long additional = 0, long stemPeak = 0) =>
            new(header.FileLength, checked(Retained + additional), Math.Max(stemPeak, checked(_peak + additional)));
    }
}
