using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>Host weight storage for the F32 loaders. The original file stays mapped, including unused
/// camera encoder and pyramid weights. The only private tensors are the rotated Q/K rows. Loading
/// copies directly into those tensors, with no intermediate weight buffer. Excludes inference.</summary>
internal readonly record struct Da3HostProfile(long MappedBytes, long OwnedBytes, Da3Preset Preset)
{
    internal long PeakBytes => OwnedBytes;
    internal bool SingleView => Preset.IsSingleView;

    internal static Da3HostProfile? Read(string path)
    {
        SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
        return FromHeader(header.Tensors, header.FileLength);
    }

    internal static Da3HostProfile? Read(SafeTensorsLoader loader)
    {
        // Use the open mapping, even when its path has since been replaced. A shape-only file
        // gives us no safe pointer to borrow, but still needs its declared lengths checked.
        long? length = null;
        SafeTensorDescriptor? first = loader.Descriptors.Values.FirstOrDefault(t => t.ByteLength > 0 && !t.DType.IsComplex && !t.DType.IsFnuz);
        if (first is not null)
        {
            using Tensor view = loader.GetTensor(first.Name);
            if (TensorFileExtents.TryGet(view, out MmapHandle? mapping, out _)) length = mapping.ByteLength;
        }
        return FromHeader(loader.Descriptors, length);
    }

    internal static Da3HostProfile? FromHeader(IReadOnlyDictionary<string, SafeTensorDescriptor> tensors, long? mappedBytes)
    {
        // SafeTensorsLoader accepts shape-only stubs. A dtype we cannot price must never
        // short-circuit validation of this or later tensors before the loader's unsafe reads.
        bool allF32 = true;
        foreach (SafeTensorDescriptor tensor in tensors.Values)
        {
            allF32 &= tensor.DType == DType.F32;
            long elements = 1;
            for (int axis = tensor.Shape.Rank - 1; axis >= 0; axis--)
            {
                long dimension = tensor.Shape[axis];
                // The encoder uses int dimensions. Match SafeTensorHeaderReader's bound
                // before computing byte counts, including for directly supplied descriptors.
                if (dimension < 0 || dimension > int.MaxValue || dimension > 0 && elements > (long.MaxValue >> 6) / dimension)
                    throw new InvalidDataException($"DA3 tensor '{tensor.Name}' has an invalid shape {tensor.Shape}.");
                elements *= dimension;
            }
            // An unused zero-element marker may have an empty span. Need checks each actual
            // weight against positive dimensions below.
            if (elements != tensor.Shape.ElementCount || tensor.ByteLength != tensor.DType.ComputeByteCount(elements)
                || tensor.DataOffset < 0 || mappedBytes < 0 || tensor.DataOffset > (mappedBytes ?? long.MaxValue) - tensor.ByteLength)
                throw new InvalidDataException($"DA3 tensor '{tensor.Name}' has an invalid file extent for {tensor.Shape}.");
        }

        Da3Preset preset;
        try
        {
            preset = Da3Preset.FromShapes(tensors, static t => t.Shape.Rank > 0
                ? t.Shape : throw new InvalidDataException($"DA3 preset tensor '{t.Name}' cannot be scalar."));
        }
        catch (NotSupportedException)
        {
            return null;
        }
        catch (KeyNotFoundException ex)
        {
            throw new InvalidDataException("A DA3 preset tensor is missing.", ex);
        }

        long Need(string name, params long[] dimensions)
        {
            if (!tensors.TryGetValue(name, out SafeTensorDescriptor? tensor))
                throw new InvalidDataException($"DA3 tensor '{name}' is missing.");
            TensorShape expected = new(dimensions);
            if (tensor.Shape != expected)
                throw new InvalidDataException($"DA3 tensor '{name}' has shape {tensor.Shape}, expected {expected}.");
            return tensor.ByteLength;
        }

        long Pair(string name, params long[] dimensions) =>
            checked(Need(name + ".weight", dimensions) + Need(name + ".bias", dimensions[0]));

        Da3Layout layout = Da3Layout.Detect(tensors);
        Dinov2Preset backbone = preset.Backbone;
        if (preset.IsSingleView && layout.FirstQkNormBlock(tensors, backbone.NumLayers) >= 0)
            throw new InvalidDataException("DA3 single-view models require attention without rotary positions and cannot load q_norm weights.");
        if (preset.Features <= 0 || preset.Features % 2 != 0 || preset.OutChannels.Any(c => c <= 0)
            || !preset.IsSingleView && (preset.Features % 8 != 0 || preset.OutChannels.Any(c => c % 4 != 0)))
            throw new InvalidDataException("Invalid DA3 head widths. The dual head's position embeddings require tap widths and half the fusion width to be multiples of four.");
        int d = backbone.HiddenSize, head = d / backbone.NumHeads;
        bool hub = layout.Official;
        string root = layout.BackbonePrefix;
        Need(root + layout.ClsTokenName, 1, 1, d);
        Need(root + (hub ? "pos_embed" : "embeddings.position_embeddings"), 1, 1 + backbone.NumPatches, d);
        Pair(root + (hub ? "patch_embed.proj" : "embeddings.patch_embeddings.projection"), d, 3, backbone.PatchSize, backbone.PatchSize);
        Pair(root + (hub ? "norm" : "layernorm"), d);
        if (!preset.IsSingleView) Need(root + layout.CameraTokenName, 1, 2, d);
        long retained = 0;
        for (int i = 0; i < backbone.NumLayers; i++)
        {
            string block = root + layout.Block(i, "");
            Pair(block + "norm1", d);
            Pair(block + "norm2", d);
            if (!hub && tensors.TryGetValue(block + "mlp.weights_in.weight", out SafeTensorDescriptor? gate))
            {
                // The split layout passes the whole dictionary to Dinov2Layer. It prefers
                // SwiGLU when both forms are present and splits the projection into equal halves.
                long rows = gate.Shape.Rank == 2 ? gate.Shape[0] : 0;
                if (rows <= 0 || rows % 2 != 0)
                    throw new InvalidDataException($"DA3 tensor '{gate.Name}' needs an even number of rows.");
                Pair(block + "mlp.weights_in", rows, d);
                Pair(block + "mlp.weights_out", d, rows / 2);
            }
            else
            {
                Pair(block + "mlp.fc1", backbone.IntermediateSize, d);
                Pair(block + "mlp.fc2", d, backbone.IntermediateSize);
            }
            Pair(block + (hub ? "attn.proj" : "attention.output.dense"), d, d);
            if (hub || tensors.ContainsKey(block + "layer_scale1.lambda1")) Need(block + (hub ? "ls1.gamma" : "layer_scale1.lambda1"), d);
            if (hub || tensors.ContainsKey(block + "layer_scale2.lambda1")) Need(block + (hub ? "ls2.gamma" : "layer_scale2.lambda1"), d);
            // Dinov2HubKeys splits the official QKV tensors into borrowed row views. Only Q and K
            // are permuted, even when their source contains V.
            long qk;
            if (hub)
            {
                qk = Pair(block + "attn.qkv", 3 * d, d) / 3 * 2;
            }
            else
            {
                string projection = block + "attention.attention.";
                qk = Pair(projection + "query", d, d) + Pair(projection + "key", d, d);
                Pair(projection + "value", d, d);
            }
            string attention = block + (hub ? "attn." : "attention.");
            if (preset.IsSingleView || i < preset.AltStart) continue;
            retained = checked(retained + qk + Pair(attention + "q_norm", head) + Pair(attention + "k_norm", head));
        }

        // The DPT and camera heads borrow their tensors. Validate the same branches and the
        // shared LayerNorm fallback as Da3DualHead before reporting a usable checkpoint.
        string h = layout.Root + "head.", scratch = h + "scratch.";
        int f = preset.Features, half = f / 2, width = preset.HeadWidth;
        for (int i = 0; i < 4; i++)
        {
            int channels = preset.OutChannels[i];
            Pair(h + $"projects.{i}", channels, width, 1, 1);
            Need(scratch + $"layer{i + 1}_rn.weight", f, channels, 3, 3);
            if (i != 2)
            {
                int kernel = i == 0 ? 4 : i == 1 ? 2 : 3;
                Pair(h + $"resize_layers.{i}", channels, channels, kernel, kernel);
            }
            void Fusion(string name)
            {
                Pair(name + ".out_conv", f, f, 1, 1);
                for (int unit = i == 3 ? 2 : 1; unit <= 2; unit++)
                    for (int conv = 1; conv <= 2; conv++)
                        Pair(name + $".resConfUnit{unit}.conv{conv}", f, f, 3, 3);
            }
            Fusion(scratch + $"refinenet{i + 1}");
            if (!preset.IsSingleView) Fusion(scratch + $"refinenet{i + 1}_aux");
        }
        Pair(scratch + "output_conv1", half, f, 3, 3);
        Pair(scratch + "output_conv2.0", 32, half, 3, 3);
        Pair(scratch + "output_conv2.2", preset.IsSingleView ? 1 : 2, 32, 1, 1);
        if (preset.IsSingleView)
        {
            Pair(scratch + "sky_output_conv2.0", 32, half, 3, 3);
            Pair(scratch + "sky_output_conv2.2", 1, 32, 1, 1);
        }
        else
        {
            Pair(h + "norm", width);
            for (int j = 0; j < 5; j++)
                Pair(scratch + $"output_conv1_aux.3.{j}", j % 2 == 0 ? half : f, j % 2 == 0 ? f : half, 3, 3);
            Pair(scratch + "output_conv2_aux.3.0", 32, half, 3, 3);
            string ln = tensors.ContainsKey(scratch + "output_conv2_aux.3.2.weight") ? "3" : "0";
            Pair(scratch + $"output_conv2_aux.{ln}.2", 32);
            Pair(scratch + "output_conv2_aux.3.5", 7, 32, 1, 1);
            string camera = layout.Root + "cam_dec.";
            Pair(camera + "backbone.0", width, width);
            Pair(camera + "backbone.2", width, width);
            Pair(camera + "fc_t", 3, width);
            Pair(camera + "fc_qvec", 4, width);
            Pair(camera + "fc_fov.0", 2, width);
        }
        return allF32 && mappedBytes.HasValue ? new Da3HostProfile(mappedBytes.Value, retained, preset) : null;
    }
}
