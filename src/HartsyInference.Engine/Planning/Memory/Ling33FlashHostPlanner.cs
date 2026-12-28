using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.ModelAssets.Metadata;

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

    /// <summary>Checks the release metadata and shard inventory before replacing any loaded model.</summary>
    internal static void RequireRelease(string directory)
    {
        // These pins also ensure the host budget above is applied only to the layout it sizes.
        Require("config.json", "07e5ab0eed549ee4bb9187ab0abb7e16e205b9ceb536d321abd2f97995095d11");
        Require("tokenizer.json", "e4089d45b9ad65634649f4d15733bd7c50cff78b8e2b42dbc150f2d60bebe050");
        Require("chat_template.jinja", "5c9fb177a887e8010f294cfd04dfa31978ce7681fde5482e35a9eda6881bb09c");
        Require("model.safetensors.index.json", "5b10da79a7bea529433bccc164672f62c4e92c66900ded3cbcba74ceb140a7ca");
        long bytes = 0;
        for (int shard = 1; shard <= 53; shard++)
        {
            string path = Path.Combine(directory, $"model-{shard:D5}-of-00053.safetensors");
            if (!File.Exists(path)) throw new HartsyInferenceException($"Ling-3.3-flash needs all 53 shards. Missing '{path}'.");
            bytes = checked(bytes + LinkedFileLength.Of(path));
        }
        if (bytes != Stored)
            throw new HartsyInferenceException($"The Ling-3.3-flash shards total {bytes} bytes. Expected {Stored}.");

        void Require(string file, string hash)
        {
            if (ArtifactProvenance.HashFile(Path.Combine(directory, file)) != hash)
                throw new HartsyInferenceException($"Expected the original inclusionAI/Ling-3.3-flash dc830a57 '{file}' (SHA-256 {hash}).");
        }
    }
}
