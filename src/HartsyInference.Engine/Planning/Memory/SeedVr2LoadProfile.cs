using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Registry;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Mandatory host tensors in RestoreService.GetOrLoadPipeline. Mapped files are separate. This
/// lower bound excludes quantized folds, optional packed copies, legacy pickle payloads and the forward.</summary>
internal readonly record struct SeedVr2LoadProfile(long Peak, long Retained, long Mapped)
{
    internal static SeedVr2LoadProfile Read(SeedVr2Files files, bool cpu)
    {
        ArchiveLoadPeak transformer = default;
        long mapped = 0, casts = 0;
        if (files.IsArchive)
        {
            try
            {
                (transformer, casts) = Official(SeedVr2CheckpointConverter.InspectOfficialPth(files.Transformer), cpu);
            }
            catch (NotSupportedException)
            {
                // Legacy pickle has no lazy descriptor set. Never open its payload to estimate it.
            }
        }
        else
        {
            SafeTensorHeader header = SafeTensorHeaderReader.Read(files.Transformer);
            mapped = header.FileLength;
            if (SeedVr2CheckpointConverter.InspectPlain(header) is { } selected && cpu)
                casts = CpuCasts(selected.Values);
        }

        SafeTensorHeader vae = SafeTensorHeaderReader.Read(files.Vae);
        mapped = checked(mapped + vae.FileLength);
        if (cpu) casts = checked(casts + CpuCasts(vae.Tensors.Values));

        long source = 0, embedding = 0;
        if (files.Embedding.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            SafeTensorHeader header = SafeTensorHeaderReader.Read(files.Embedding);
            mapped = checked(mapped + header.FileLength);
            if (!header.Tensors.TryGetValue("pos_emb", out SafeTensorDescriptor? positive))
                throw new InvalidDataException("SeedVR2 requires a pos_emb tensor in the positive embedding.");
            embedding = EmbeddingBytes(positive.Shape);
        }
        else
        {
            using PytorchPickleLoader reader = new();
            try
            {
                reader.OpenLazy(files.Embedding);
                if (!reader.Descriptors.TryGetValue("pos_emb", out PytorchTensorDescriptor? positive)
                    && !reader.Descriptors.TryGetValue("data", out positive))
                    throw new InvalidDataException("SeedVR2 needs a bare positive embedding or a pos_emb entry.");
                source = positive.DType.ComputeByteCount(positive.Shape.ElementCount);
                embedding = EmbeddingBytes(positive.Shape);
            }
            catch (NotSupportedException)
            {
                // The embedding may also be a legacy pickle.
            }
        }
        return Combine(transformer, casts, embedding, source, mapped);
    }

    private static long EmbeddingBytes(TensorShape shape)
    {
        if (shape.Rank != 2) throw new InvalidDataException("SeedVR2 positive embedding must have shape [tokens, dim].");
        return DType.F32.ComputeByteCount(shape.ElementCount);
    }

    internal static (ArchiveLoadPeak Transformer, long Casts) Official(IReadOnlyList<PytorchTensorDescriptor> selected, bool cpu)
    {
        ArchiveLoadPeak transformer = ArchiveLoadPeak.Calculate(selected, DType.F16);
        // The official loader owns the F16 casts even after the CPU takes another copy.
        return (transformer, cpu ? checked(transformer.Retained * 2) : 0);
    }

    internal static long CpuCasts(IEnumerable<SafeTensorDescriptor> weights) =>
        weights.Where(static t => t.DType != DType.F32).Sum(static t => DType.F32.ComputeByteCount(t.Shape.ElementCount));

    internal static SeedVr2LoadProfile Combine(ArchiveLoadPeak transformer, long casts, long embedding, long source, long mapped)
    {
        long retained = checked(transformer.Retained + casts + embedding);
        return new SeedVr2LoadProfile(Math.Max(transformer.Peak, checked(retained + source)), retained, mapped);
    }

    internal MemoryReservation? Reserve(HostMemoryReading reading, CancellationToken cancel)
    {
        if (Peak == 0) return null;
        return MemoryReservation.AcquireHost(reading, Peak, cancel);
    }
}
