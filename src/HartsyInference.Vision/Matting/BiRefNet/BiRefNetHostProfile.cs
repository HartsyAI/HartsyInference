using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Dinov2;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>The borrowed checkpoint, owned F32 copies, conversion high-water mark and width
/// of the full-resolution join before the final matte projection.</summary>
internal readonly record struct BiRefNetHostProfile(long MappedBytes, long OwnedBytes, long LoadPeakBytes, long JoinedChannels,
    long GateChannels = 0)
{
    /// <summary>Inspect borrowed views of this same mapping. Splitting QKV creates views, never casts.
    /// The lenient loader also accepts header stubs, which must never reach a CPU kernel.</summary>
    internal static BiRefNetHostProfile? Read(SafeTensorsLoader loader, long length)
    {
        foreach (SafeTensorDescriptor tensor in loader.Descriptors.Values)
        {
            long elements = 1;
            for (int axis = 0; axis < tensor.Shape.Rank; axis++)
            {
                if (tensor.Shape[axis] <= 0) throw new InvalidDataException($"Invalid BiRefNet shape for {tensor.Name}.");
                elements = checked(elements * tensor.Shape[axis]);
            }
            if (tensor.DType.IsQuantized || tensor.DType.SizeInBytes <= 0 ||
                tensor.ByteLength != checked(elements * tensor.DType.SizeInBytes))
                throw new InvalidDataException($"Invalid BiRefNet tensor extent for {tensor.Name}.");
        }
        Dictionary<string, Tensor> source = loader.GetAllTensors();
        try
        {
            Dictionary<string, Tensor> converted = BiRefNetCheckpointConverter.Convert(source);
            try { return Inspect(converted, length); }
            finally
            {
                foreach ((string key, Tensor view) in converted)
                    if (!ReferenceEquals(source.GetValueOrDefault(key), view)) view.Dispose();
            }
        }
        finally
        {
            foreach (Tensor tensor in source.Values) tensor.Dispose();
        }
    }

    /// <summary>Follow the real key lookups and copy order without reading tensor data.</summary>
    internal static BiRefNetHostProfile? Inspect(IReadOnlyDictionary<string, Tensor> converted, long length)
    {
        foreach (Tensor source in converted.Values)
            if (source.DType != DType.F32 && source.DType != DType.F16 && source.DType != DType.BF16)
                return null;
        using BiRefNetWeights weights = new(inspect: true);
        bool v2 = BiRefNetCheckpointConverter.IsV2(converted);
        if (v2)
        {
            InspectBackbone(converted, weights);
            new BiRefNetV2Squeeze().LoadWeights(converted, weights);
            new BiRefNetV2Decoder().LoadWeights(converted, weights);
        }
        else
        {
            new BiRefNetSwinBackbone().LoadWeights(converted, weights);
            new BiRefNetBasicDecBlk().LoadWeights(converted, "squeeze_module.0", weights);
            new BiRefNetDecoder().LoadWeights(converted, weights);
        }
        TensorShape head = converted[v2 ? "decoder.conv_out1.weight" : "decoder.conv_out1.0.weight"].Shape;
        long feature = converted[v2 ? "decoder.decoder_blocks.3.conv_out.weight" : "decoder.decoder_block1.conv_out.weight"].Shape[0];
        long detail = converted[v2 ? "decoder.inward_refs.4.ipt_blk.blocks.3.weight" : "decoder.ipt_blk1.conv_out.weight"].Shape[0];
        if (head.Rank != 4 || head[0] != 1 || head[1] != checked(feature + detail) || head[2] != 1 || head[3] != 1)
            throw new InvalidDataException("Invalid BiRefNet full-resolution projection.");
        return new BiRefNetHostProfile(length, weights.OwnedBytes, weights.PeakBytes, head[1],
            v2 ? FullResolutionGate(converted, feature, detail) : 0);
    }

    // In BiRefNetV2InwardReference.ConvGate both input maps and each using declaration
    // survive until the output has been written. The later join is a separate phase.
    private static long FullResolutionGate(IReadOnlyDictionary<string, Tensor> converted, long feature, long detail)
    {
        const string Prefix = "decoder.inward_refs.4.gate.";
        long Channels(string key) => converted[$"{Prefix}{key}.weight"].Shape[0];
        checked
        {
            long a = Channels("conv_sem_align"), b = Channels("conv_det_align"), both = a + b;
            long point = Channels("branch_1x1"), local = Channels("branch_3x3.0"), localPoint = Channels("branch_3x3.1");
            long logits = Channels("conv_out");
            if (localPoint != point || Channels("norm") != point || logits != detail)
                throw new InvalidDataException("Invalid BiRefNet-v2 full-resolution gate.");
            // The sum and its normalized copy each have the point branch's shape.
            return feature + detail + a + b + both + point + local + localPoint + 2 * point + logits;
        }
    }

    // As in the standalone encoder inventory, F32 shape markers make DINOv3 validate the
    // preset while borrowing every input. Only weights it actually enumerates get priced.
    private static void InspectBackbone(IReadOnlyDictionary<string, Tensor> converted, BiRefNetWeights weights)
    {
        (Dinov2Preset preset, _) = BiRefNetV2Model.Backbone(converted);
        Dictionary<string, Tensor> shapes = new(StringComparer.Ordinal);
        Dictionary<Tensor, Tensor> sources = [];
        try
        {
            foreach ((string key, Tensor value) in converted)
            {
                if (!key.StartsWith("bb.", StringComparison.Ordinal)) continue;
                Tensor marker = new(value.Shape, DType.F32);
                shapes.Add(key, marker);
                sources.Add(marker, value);
            }
            using Dinov3VisionEncoder encoder = new(preset);
            encoder.LoadWeights(shapes, "bb");
            foreach (Tensor weight in encoder.EnumerateWeights()) weights.Take(sources[weight]);
        }
        finally
        {
            foreach (Tensor marker in shapes.Values) marker.Dispose();
        }
    }
}
