using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Plans a streamed Hy4 text load against both the engine's opt-in limit and current free host memory.</summary>
internal static class Hy4FlashHostPlanner
{
    internal static StreamedTextContext Context { get; } = new("Hy4 Flash", Hy4FlashConfig.ModelType, HfTextDirectoryLoader.MaxSequenceTokens);

    internal static void CheckPrompt(string directory, TextRequest request, Hy4FlashTextModel? loaded)
    {
        if (request.RawTokenIds is not null || request.Messages.Count == 0) return;
        (ILlmTokenizer tokenizer, IChatTemplate template) = loaded is null
            ? Hy4FlashTextModel.ReadPromptAssets(directory) : (loaded.Tokenizer, loaded.Template);
        Context.CheckPrompt(request, tokenizer, template);
    }

    internal static MemoryEstimate Estimate(Hy4FlashStreamingProfile profile) => Memory(profile).Estimate();

    internal static ResidencyPlan Plan(string directory, long budget, long? availableBytes)
    {
        HostMemoryReading machine = new(null, availableBytes, null);
        return Memory(Hy4FlashStreamingProfile.Inspect(directory, HfTextDirectoryLoader.MaxSequenceTokens)).Evaluate(budget,
            new MemoryPolicy(), machine, machine, cached: false).RequireFit();
    }

    internal static StreamedTextMemory.Admission Assess(string directory, long budget, MemoryPolicy limits, Hy4FlashStreamingProfile? loaded,
        Func<HostMemoryReading> probe, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        Hy4FlashStreamingProfile profile = loaded ?? Hy4FlashStreamingProfile.Inspect(directory, HfTextDirectoryLoader.MaxSequenceTokens);
        return Memory(profile).Assess(budget, limits, probe, cancel, loaded is not null);
    }

    private static StreamedTextMemory Memory(Hy4FlashStreamingProfile profile)
    {
        ResidencyDemand demand = new()
        {
            DenseBytes = profile.DenseBytes,
            ExpertBytes = profile.ExpertBytes,
            EngramBytes = profile.EngramBytes,
            WorkingSet = new Dictionary<ResidencyAccount, long>
            {
                [ResidencyAccount.DenseWeights] = profile.DenseWorkingBytes,
                [ResidencyAccount.RoutedExperts] = profile.ExpertWorkingBytes,
                [ResidencyAccount.ConversionWorkspace] = profile.ConversionBytes,
                [ResidencyAccount.KvCache] = profile.SequenceBytes,
                [ResidencyAccount.Activations] = profile.ActivationBytes,
            },
            HeadroomBytes = 4L << 30,
        };
        return new StreamedTextMemory("Hy4 Flash", Hy4FlashConfig.ModelType, demand, profile.MappedBytes, profile.RetainedBytes);
    }
}
