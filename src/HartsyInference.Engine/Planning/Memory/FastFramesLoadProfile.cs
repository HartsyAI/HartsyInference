using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Mandatory host allocations for the archive or CPU safetensors route. The refiner and pixel
/// decoder mappings open after the last generator conversion.</summary>
internal sealed record FastFramesLoadProfile(HostMemoryEstimate Estimate, bool IncludesEncoder)
{
    /// <summary>Both the training archive and the released safetensors generator run the same recipe.
    /// Match the registered family without opening unrelated video checkpoints to inspect their variants.</summary>
    internal static FastFramesRecipe? RecipeFor(ModelSpec spec) =>
        spec.Modality == Modality.Video && spec.LocalPath is not null
            ? VideoRecipeRegistry.Resolve(spec.Catalog?.Id ?? ModelSelector.Parse(spec.Requested).Id) as FastFramesRecipe : null;

    /// <summary>The generic safetensors header excludes the decoder, refiner, umT5 and dynamic cache.
    /// The CPU host-limit path already checks its known minimum before rejecting an unverified bound.</summary>
    internal static string? UnsupportedPolicy(MemoryPolicy memory, bool cpu)
    {
        if (!cpu && (!memory.AllowsCpuOffload || memory.Mode == "gpu"))
            return "FastFrames can offload its frame cache independently of weight streaming. GPU-only execution cannot be guaranteed.";
        if (memory.PinnedRamLimitBytes is not null || !cpu && (memory.RamLimitBytes is not null
            || memory.RamReserveBytes is > 0 || !memory.AllowsStorage || memory.ConstrainsVram))
            return "FastFrames safetensors do not have a verified memory bound for the generator, companion models and frame cache. "
                + "The requested memory policy cannot be guaranteed.";
        return null;
    }

    internal static bool Supports(string path, bool cpu) => FastFramesRecipe.IsTrainingCheckpoint(path)
        || cpu && CheckpointSource.TrySniff(path, out ModelFormat format) && format == ModelFormat.SafeTensors;

    internal static FastFramesLoadProfile Read(string path, bool cpu, bool cpuText, int frames)
    {
        (string refiner, string decoder) = FastFramesRecipe.Companions(path);
        if (cpu && !FastFramesRecipe.IsTrainingCheckpoint(path))
        {
            SafeTensorHeader generator = SafeTensorHeaderReader.Read(path);
            return FromCpuHeader(generator, FastFramesCompanion.Refiner(SafeTensorHeaderReader.Read(refiner)),
                FastFramesCompanion.Decoder(SafeTensorHeaderReader.Read(decoder)), FastFramesEncoder.ReadLocal(), cpuText,
                frames, EngineKnobs.FrameCacheOffload.Value == true);
        }
        IReadOnlyList<PytorchTensorDescriptor> tensors = FastFramesRecipe.InspectGenerator(path);
        return FromDescriptors(tensors, cpu, FastFramesCompanion.Refiner(SafeTensorHeaderReader.Read(refiner)),
            FastFramesCompanion.Decoder(SafeTensorHeaderReader.Read(decoder)), FastFramesTransformer.Read(tensors, cpu),
            FastFramesEncoder.ReadLocal(), cpuText, frames, EngineKnobs.FrameCacheOffload.Value == true);
    }

    /// <summary>Follow the archive reader in storage order. Reordering and conversion each overlap the
    /// source tensor but never overlap each other. Earlier output tensors stay live through the entire load.</summary>
    internal static FastFramesLoadProfile FromDescriptors(IReadOnlyList<PytorchTensorDescriptor> tensors, bool cpu,
        FastFramesCompanion refiner, FastFramesCompanion decoder, FastFramesTransformer? transformer = null,
        FastFramesEncoder? encoder = null, bool? cpuText = null, int? frames = null, bool offload = false)
    {
        DType target = FastFramesRecipe.GeneratorType(cpu);
        (long retained, long peak) = ArchiveLoadPeak.Calculate(tensors, target);
        return Combine(new HostMemoryPart("generator_ema " + target.Name, retained, 0, true), peak, cpu, refiner, decoder,
            transformer, encoder, cpuText ?? cpu, frames, offload);
    }

    internal static FastFramesLoadProfile FromCpuHeader(SafeTensorHeader header, FastFramesCompanion refiner,
        FastFramesCompanion decoder, FastFramesEncoder? encoder, bool cpuText, int frames, bool offload)
    {
        (FastFramesTransformer transformer, long copies) = FastFramesTransformer.ReadCpu(header);
        HostMemoryPart generator = new("generator F32 copies", copies, header.FileLength, true);
        return Combine(generator, copies, true, refiner, decoder, transformer, encoder, cpuText, frames, offload);
    }

    private static FastFramesLoadProfile Combine(HostMemoryPart generator, long peak, bool cpu, FastFramesCompanion refiner,
        FastFramesCompanion decoder, FastFramesTransformer? transformer, FastFramesEncoder? encoder, bool cpuText,
        int? frames, bool offload)
    {
        checked
        {
            List<HostMemoryPart> parts = [generator];
            long retained = generator.OwnedBytes;
            long mapped = generator.MappedBytes;
            long combined = peak + mapped;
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
            }

            // Only one of the prompt cast and the later rollout is live. Use the higher requirement,
            // including on a warm clip where both operations recur without a new weight conversion.
            long cast = cpuText ? encoder?.CpuProjectionBytes ?? 0 : 0;
            HostVideoBudget? clip = frames is int pixels && transformer is not null
                ? FastFramesClip.Estimate(pixels, cpu, transformer, offload, decoder.DecoderConfig) : null;
            if (clip is not null && clip.RequiredBytes >= cast)
            {
                Stage("prompt embedding", 0, clip.PromptEmbeddingBytes, clip.PromptEmbeddingBytes);
                if (clip.FrameCacheBytes is long rows) Stage("CPU frame K/V", 0, rows, rows);
                if (clip.DecoderHistoryBytes > 0)
                    Stage("CPU decoder history", 0, clip.DecoderHistoryBytes, clip.DecoderHistoryBytes);
                Stage("decoded pixels and buffered RGB", 0, clip.OutputPeakBytes, clip.OutputPeakBytes);
            }
            else if (cast > 0)
                Stage("CPU prompt projection cast", 0, cast, cast);

            long scratch = peak - retained;
            if (scratch > 0) parts.Add(new HostMemoryPart("conversion peak above retained storage", scratch, 0, true));
            return new FastFramesLoadProfile(new HostMemoryEstimate
            {
                Declared = false,
                OwnedBytes = peak,
                StagedBytes = peak,
                ConversionScratchBytes = scratch,
                Video = clip,
                FirstPromptBytes = encoder?.PromptBytes ?? 0,
                LoadPeakWithMappings = combined,
                MappedBytes = mapped,
                Parts = parts,
            }, encoder is not null) { PromptCastBytes = cast, CpuOnly = cpu && cpuText };
        }
    }

    private long PromptCastBytes { get; init; }
    private bool CpuOnly { get; init; }

    // The primary owns the generator, refiner and decoder. A separate text encoder can still use a GPU.
    // Keep placement validation intact and scope only the claims for this load.
    private MemoryPolicy LoadPolicy(MemoryPolicy memory) => memory with
    {
        RamReserve = memory.RamReserveBytes == 0 ? null : memory.RamReserve,
        VramReserve = CpuOnly || memory.VramReserveBytes == 0 ? null : memory.VramReserve,
        VramLimit = CpuOnly ? null : memory.VramLimit,
        CpuOffload = CpuOnly ? null : memory.CpuOffload,
    };


    internal MemoryFit Preview(HostMemoryReading machine, MemoryPolicy memory, VramTier tier, long? missingBias = null)
    {
        memory = LoadPolicy(memory);
        long work = checked(missingBias.GetValueOrDefault() + Math.Max(PromptCastBytes, Estimate.Video?.RequiredBytes ?? 0));
        string reuse = missingBias.HasValue
            ? $"Cached default components. This clip needs at least {MemoryReservation.Size(work)} more. "
            : "Cold load with default components. ";
        return RecipeMemoryAdmission.PreviewHostLoad(machine, memory, tier, Estimate, reuse + Explanation(memory), missingBias.HasValue, work);
    }

    internal MemoryReservation? Admit(HostMemoryReading machine, MemoryPolicy memory, bool cached, CancellationToken cancel)
    {
        memory = LoadPolicy(memory);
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
        + ClipExplanation()
        + (RecipeMemoryAdmission.RequiresProfile(memory) ? " The requested memory policy cannot be guaranteed." : "");

    private string ClipExplanation()
    {
        if (Estimate.Video is not { } clip) return "The frame cache and full generation peak are unprofiled.";
        string cache = clip.FrameCacheBytes is long rows
            ? $"CPU frame K/V needs {MemoryReservation.Size(rows)}."
            : "GPU placement determines host K/V at rollout.";
        return $"For {clip.PixelFrames} frames ({clip.LatentFrames} latents), {cache} "
            + $"Output buffers and decoder history need {MemoryReservation.Size(clip.OutputPeakBytes + clip.DecoderHistoryBytes)}. "
            + "Prompt conversion ends before rollout. Additional workspace and the full peak are unknown.";
    }
}
