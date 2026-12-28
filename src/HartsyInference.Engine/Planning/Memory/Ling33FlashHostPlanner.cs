using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Ling33Flash;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Admission for the pinned Ling-3.3-flash FP8 release. The complete model is mapped, never expanded at once.</summary>
internal static class Ling33FlashHostPlanner
{
    /// <summary>Text-only context supported by this CPU working set.</summary>
    internal const int ContextTokens = 2048;

    private const long GiB = 1L << 30;
    private const long Stored = 566_681_940_319;
    private const long Experts = 68L * 512 * 3 * (4096 * 1280 + 32 * 10 * sizeof(float));

    internal static StreamedTextContext Context { get; } = new("Ling-3.3-flash", Ling33FlashTextModel.ModelType, ContextTokens);
    internal static StreamedTextMemory Memory { get; } = CreateMemory();

    internal static long RequireBudget(long? budget)
    {
        if (budget is null or <= 0)
            throw new HartsyInferenceException("Ling-3.3-flash CPU streaming is disabled. Set EngineOptions.Ling33FlashStreamingBudgetBytes explicitly.");
        return budget.Value;
    }

    /// <summary>Checks the operator budget and measured free RAM independently of model availability.</summary>
    internal static ResidencyPlan Plan(long? budget, long? available)
    {
        long limit = RequireBudget(budget);
        if (available is null)
            throw new HartsyInferenceException("Cannot establish available host memory for Ling-3.3-flash.");
        HostMemoryReading machine = new(null, available, null);
        return Memory.Evaluate(limit, new MemoryPolicy(), machine, machine, cached: false).RequireFit();
    }

    private static StreamedTextMemory CreateMemory()
    {
        // 63 KDA recurrent and convolution states plus nine MLA latent and raw indexer key/gate caches.
        const long sequence = sizeof(float) * (63L * 8192 * (128 + 3 * 3) + 9L * ContextTokens * (512 + 64 + 2 * 128));
        ResidencyDemand demand = new()
        {
            DenseBytes = Stored - Experts,
            ExpertBytes = Experts,
            EngramBytes = 0,
            WorkingSet = new Dictionary<ResidencyAccount, long>
            {
                [ResidencyAccount.DenseWeights] = 2 * GiB, // largest expanded dense layer and folded attention
                [ResidencyAccount.RoutedExperts] = GiB / 4, // shared, selected and packed projections
                [ResidencyAccount.ConversionWorkspace] = GiB, // temporary FP8 conversions and checkpoint metadata
                [ResidencyAccount.KvCache] = sequence,
                [ResidencyAccount.Activations] = 2 * GiB,
            },
            HeadroomBytes = 4 * GiB,
        };
        // The mapped model retains no expanded decoder layers or sequence state between requests.
        return new StreamedTextMemory(Context.Name, Context.Family, demand, Stored);
    }

    private static readonly PinnedTextRelease Release = new(
        "inclusionAI/Ling-3.3-flash dc830a57",
        Config: "07e5ab0eed549ee4bb9187ab0abb7e16e205b9ceb536d321abd2f97995095d11",
        Tokenizer: "e4089d45b9ad65634649f4d15733bd7c50cff78b8e2b42dbc150f2d60bebe050",
        Template: "5c9fb177a887e8010f294cfd04dfa31978ce7681fde5482e35a9eda6881bb09c",
        Index: "5b10da79a7bea529433bccc164672f62c4e92c66900ded3cbcba74ceb140a7ca",
        Inventory: "bfecdadd56fba93190ee4bbbbfffe37d368432b8b226e26e4c108ac9a11ddbfe",
        PayloadBytes: 566_654_500_960, ShardedBytes: Stored, ShardCount: 53);

    /// <summary>Checks the release pins and the exact weight inventory before replacing a loaded model.</summary>
    internal static VerifiedTextCheckpoint RequireRelease(string directory, CancellationToken cancel = default) => Release.Open(directory, cancel);
}
