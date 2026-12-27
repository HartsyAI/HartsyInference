using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Segmentation.Sam3;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Minimum private storage for the standalone text-grounded image runner. This covers the eager
/// loader, known backbone conversions and shared RoPE tables. Detector activations and masks remain unpriced.</summary>
internal readonly record struct Sam3MemoryProfile(long SourceBytes, long WidenedBytes, long RopeBytes,
    long ArchivePeakBytes, long MappingBytes)
{
    internal long RetainedBytes => checked(SourceBytes + WidenedBytes + RopeBytes);

    /// <summary>Follow AnyFormatCheckpointLoader's content detection, including safetensors repacked as .pt.
    /// The legacy flat pickle loader has no metadata-only route.</summary>
    internal static Sam3MemoryProfile? Read(string path)
    {
        if (AnyFormatCheckpointLoader.IsSafeTensors(path))
        {
            SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
            return FromDescriptors(header.Tensors.Values.Select(t => new PytorchTensorDescriptor
            {
                Name = t.Name, Shape = t.Shape, DType = t.DType,
            }), header.FileLength);
        }
        if (!PytorchPickleLoader.IsZipCheckpoint(path)) return null;
        using PytorchPickleLoader loader = new();
        loader.OpenLazy(path);
        return FromDescriptors(loader.Descriptors.Values);
    }

    internal static Sam3MemoryProfile FromDescriptors(IEnumerable<PytorchTensorDescriptor> tensors, long mappingBytes = 0)
    {
        checked
        {
            long source = 0, widened = 0, peak = 0;
            foreach (PytorchTensorDescriptor tensor in tensors)
            {
                long elements = 1;
                for (int i = 0; i < tensor.Shape.Rank; i++)
                {
                    long extent = tensor.Shape[i];
                    if (extent < 0) throw new InvalidDataException("Negative SAM 3 tensor extent.");
                    elements *= extent;
                }
                // Both eager readers allocate by name, including tracker keys and aliases of one storage.
                if (tensor.DType.IsQuantized || tensor.DType.SizeInBytes <= 0)
                    throw new NotSupportedException($"Unsupported SAM 3 source type {tensor.DType}.");
                long bytes = elements * tensor.DType.SizeInBytes;
                source += bytes;
                peak = Math.Max(peak, source + (tensor.RequiresReorder ? bytes : 0));
                if (tensor.DType != DType.F32 && BackboneCast(tensor.Name))
                    widened += elements * sizeof(float);
            }
            if (source == 0) throw new InvalidDataException("Empty SAM 3 checkpoint.");
            Sam3Config config = new();
            long rope = 4L * config.PatchGrid * config.PatchGrid * (config.VitEmbedDim / config.VitNumHeads) * sizeof(float);
            return new Sam3MemoryProfile(source, widened, rope, peak, mappingBytes);
        }
    }

    // Sam3WeightAccess.Require keeps the source and returns an F32 copy. Restrict this minimum to the
    // complete ViT trunk, the three retained FPN scales and the text tower (without its unused projection).
    private static bool BackboneCast(string name)
    {
        if (name.StartsWith("model.", StringComparison.Ordinal)) name = name[6..];
        if (name.EndsWith(".freqs_cis", StringComparison.Ordinal) || name.EndsWith(".attn_mask", StringComparison.Ordinal)
            || name.EndsWith(".position_ids", StringComparison.Ordinal)) return false;
        const string vision = "detector.backbone.vision_backbone.";
        const string language = "detector.backbone.language_backbone.";
        return name.StartsWith(vision + "trunk.", StringComparison.Ordinal)
            || name.StartsWith(vision + "convs.0.", StringComparison.Ordinal)
            || name.StartsWith(vision + "convs.1.", StringComparison.Ordinal)
            || name.StartsWith(vision + "convs.2.", StringComparison.Ordinal)
            || name.StartsWith(language, StringComparison.Ordinal) && name != language + "encoder.text_projection";
    }

    /// <summary>The source image spans loading and preprocessing. ZIP reorder scratch and the transient
    /// safetensors map both disappear before widening, RoPE creation and normalization.</summary>
    internal PartialHostAdmission Admission(int width, int height, bool cached) =>
        Admission(width, height, cached, out _);

    /// <summary>After loading, only the preprocessing workspace has yet to materialize.</summary>
    internal PartialHostAdmission Admission(int width, int height, bool cached, out long coldLoadBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        checked
        {
            long interleaved = (long)width * height * 3;
            long sourceImage = interleaved * sizeof(float);
            long edge = new Sam3Config().ImageSize;
            long normalized = edge * edge * 3 * sizeof(float);
            // Sam3Preprocessor first resizes interleaved RGB into a float array, then reads
            // that array into the normalized tensor. The byte array can die after resizing.
            long preprocessing = normalized + Math.Max(interleaved, normalized);
            long retained = RetainedBytes;
            long temporary = cached ? preprocessing : Math.Max(preprocessing, ArchivePeakBytes - retained);
            coldLoadBytes = cached ? 0 : retained + (temporary - preprocessing);
            long mapped = cached ? 0 : MappingBytes;
            HostMemoryEstimate weights = new()
            {
                Declared = false, OwnedBytes = retained, StagedBytes = retained, MappedBytes = mapped,
                // Only mapping bytes beyond the later private phase increase the physical peak.
                LoadPeakWithMappings = Math.Max(retained, SourceBytes + mapped - temporary),
                Parts = retained == 0 ? [] :
                [
                    new("SAM 3 source tensors", SourceBytes, mapped, true),
                    new("SAM 3 backbone F32 copies", WidenedBytes, 0, true),
                    new("SAM 3 RoPE", RopeBytes, 0, true),
                ],
            };
            return new PartialHostAdmission("SAM 3", weights, sourceImage + temporary,
                "SAM 3 CPU load and preprocessing", false);
        }
    }
}
