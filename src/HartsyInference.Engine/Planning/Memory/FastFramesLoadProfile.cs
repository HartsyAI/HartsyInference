using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Catalog;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Mandatory host allocations for the training archive route. A generator is owned even on a GPU.
/// The refiner and pixel decoder mappings open after the last generator conversion.</summary>
internal sealed record FastFramesLoadProfile(HostMemoryEstimate Estimate, bool IncludesEncoder)
{
    internal static FastFramesRecipe? RecipeFor(ModelSpec spec) =>
        spec.Modality == Modality.Video && spec.LocalPath is string path && FastFramesRecipe.IsTrainingCheckpoint(path)
            ? VideoRecipeRegistry.Resolve(RecipeResolution.VideoFamilyIdFor(spec)) as FastFramesRecipe : null;

    internal static FastFramesLoadProfile Read(string path, bool cpu, bool cpuText)
    {
        (string refiner, string decoder) = FastFramesRecipe.Companions(path);
        IReadOnlyList<PytorchTensorDescriptor> tensors = FastFramesRecipe.InspectGenerator(path);
        return FromDescriptors(tensors, cpu, FastFramesCompanion.Refiner(SafeTensorHeaderReader.Read(refiner)),
            FastFramesCompanion.Decoder(SafeTensorHeaderReader.Read(decoder)), FastFramesTransformer.Read(tensors, cpu),
            FastFramesEncoder.ReadLocal(), cpuText);
    }

    /// <summary>Follow the archive reader in storage order. Reordering and conversion each overlap the
    /// source tensor but never overlap each other. Earlier output tensors stay live through the entire load.</summary>
    internal static FastFramesLoadProfile FromDescriptors(IReadOnlyList<PytorchTensorDescriptor> tensors, bool cpu,
        FastFramesCompanion refiner, FastFramesCompanion decoder, FastFramesTransformer? transformer = null,
        FastFramesEncoder? encoder = null, bool? cpuText = null)
    {
        DType target = FastFramesRecipe.GeneratorType(cpu);
        long retained = 0;
        long peak = 0;
        checked
        {
            foreach (PytorchTensorDescriptor tensor in tensors)
            {
                long source = tensor.DType.ComputeByteCount(tensor.Shape.ElementCount);
                long output = target.ComputeByteCount(tensor.Shape.ElementCount);
                long temporary = tensor.RequiresReorder ? source : 0;
                if (tensor.DType != target) temporary = Math.Max(temporary, output);
                peak = Math.Max(peak, retained + source + temporary);
                retained += output;
            }
            List<HostMemoryPart> parts = [new("generator_ema " + target.Name, retained, 0, true)];
            long mapped = 0;
            long combined = peak;
            void Stage(string name, long mapping, long owned, long stagePeak)
            {
                mapped = checked(mapped + mapping);
                long live = checked(retained + stagePeak);
                peak = Math.Max(peak, live);
                combined = Math.Max(combined, checked(live + mapped));
                retained = checked(retained + owned);
                parts.Add(new HostMemoryPart(name, owned, mapping, true));
            }

            // Follow Construct in order. A stage starts only after the previous conversion scratch is gone.
            if (transformer is not null) Stage("Wan transformer copies", 0, transformer.Retained, transformer.Peak);
            Stage("KV refiner", refiner.Mapped, refiner.Retained, refiner.Peak);
            Stage("pixel decoder", decoder.Mapped, decoder.Retained, decoder.Peak);
            if (encoder is not null)
            {
                Stage("umT5", encoder.Mapped, encoder.Retained, encoder.Peak);
                Stage("first prompt position bias", 0, encoder.PromptBytes, encoder.PromptBytes);
                if (cpuText ?? cpu)
                    Stage("CPU prompt projection cast", 0, encoder.CpuProjectionBytes, encoder.CpuProjectionBytes);
            }

            long scratch = peak - retained;
            if (scratch > 0) parts.Add(new HostMemoryPart("conversion peak above retained storage", scratch, 0, true));
            return new FastFramesLoadProfile(new HostMemoryEstimate
            {
                Declared = false,
                OwnedBytes = peak,
                StagedBytes = peak,
                ConversionScratchBytes = scratch,
                FirstPromptBytes = encoder?.PromptBytes ?? 0,
                LoadPeakWithMappings = combined,
                MappedBytes = mapped,
                Parts = parts,
            }, encoder is not null);
        }
    }

    internal static MemoryReservation ReservePrompt(HostMemoryReading reading, long bytes, CancellationToken cancel)
    {
        List<MemoryClaim> claims = [new MemoryClaim("host", bytes, reading.LoadRoom(allowStorage: true))];
        if (reading.AvailableCommitBytes is long commit) claims.Add(new MemoryClaim("commit", bytes, commit));
        return MemoryReservation.Acquire(claims, cancel);
    }

    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy memory, VramTier tier) =>
        RecipeMemoryAdmission.PreviewHostLoad(machine, memory, tier, Estimate, Explanation(memory));

    internal MemoryReservation? Admit(HostMemoryReading machine, MemoryPolicy memory, bool cached, CancellationToken cancel)
    {
        List<MemoryClaim> claims = RecipeMemoryAdmission.HostClaims(machine, memory, cached, Estimate, streamed: false);
        if (RecipeMemoryAdmission.RequiresProfile(memory))
        {
            RecipeMemoryAdmission.ValidateClaims(claims);
            throw new NotSupportedException(Explanation(memory));
        }
        return claims.Count == 0 ? null : MemoryReservation.Acquire(claims, cancel);
    }

    private string Explanation(MemoryPolicy memory) =>
        $"FastFrames needs at least {MemoryReservation.Size(Estimate.OwnedBytes)} of host allocations. "
        + (IncludesEncoder ? $"First-prompt position biases account for {MemoryReservation.Size(Estimate.FirstPromptBytes)} of those allocations. "
            : "The umT5 encoder was not profiled. ")
        + $"Separate file mappings cover {MemoryReservation.Size(Estimate.MappedBytes)}. "
        + "The frame cache and full generation peak are unprofiled."
        + (RecipeMemoryAdmission.RequiresProfile(memory) ? " The requested memory policy cannot be guaranteed." : "");
}
