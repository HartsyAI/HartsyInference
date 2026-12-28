using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.GlmLoop;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Admission for the original MXFP8 GLM-5.4 text decoder. These figures cover one short CPU sequence.</summary>
internal static class GlmLoopHostPlanner
{
    internal const int ContextTokens = 512;
    // Preserve the release profile and prefix capacity while enforcing the 512-token service limit.
    internal const int CacheRows = ContextTokens + 1;
    private const long GiB = 1L << 30;
    private const long Stored = 780_238_652_828;
    private const long Experts = 75L * 256 * 3 * 6144 * 2048 / 32 * 33;

    internal static StreamedTextContext Context { get; } = new("GLM-5.4", GlmLoopTextModel.ModelType, ContextTokens, CacheRows);
    private static readonly StreamedTextMemory Cold = CreateMemory();

    internal static string? Refusal(int prompt, int generation) => Context.Refusal(prompt, generation);

    internal static long RequireBudget(long? budget)
    {
        if (budget is null or <= 0)
            throw new HartsyInferenceException("GLM-5.4 CPU inference is disabled. Set EngineOptions.Glm54StreamingBudgetBytes explicitly.");
        return budget.Value;
    }

    internal static ResidencyPlan Plan(long? budget, long? available)
    {
        long limit = RequireBudget(budget);
        if (available is null)
            throw new HartsyInferenceException("Cannot establish available host memory for GLM-5.4.");
        HostMemoryReading machine = new(null, available, null);
        return Cold.Evaluate(limit, new MemoryPolicy(), machine, machine, cached: false).RequireFit();
    }

    /// <summary>Each physical layer retains its two folded F32 matrices through every visit.
    /// Only those known private bytes reduce the next claim. The limits still cover the entire working set.</summary>
    internal static StreamedTextMemory Memory(long foldedBytes = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(foldedBytes);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(foldedBytes, Cold.Demand.WorkingSet[ResidencyAccount.DenseWeights]);
        return foldedBytes == 0 ? Cold : Cold with { RetainedBytes = foldedBytes };
    }

    private static StreamedTextMemory CreateMemory()
    {
        ResidencyDemand demand = new()
        {
            DenseBytes = Stored - Experts,
            ExpertBytes = Experts,
            EngramBytes = 0,
            WorkingSet = new Dictionary<ResidencyAccount, long>
            {
                // Folded key/value matrices occupy 4.27 GiB. Allow for widened routers and mappings in active use.
                [ResidencyAccount.DenseWeights] = 7 * GiB,
                [ResidencyAccount.RoutedExperts] = GiB,
                [ResidencyAccount.ConversionWorkspace] = 2 * GiB,
                [ResidencyAccount.KvCache] = 106L * CacheRows * (512 + 64 + 128) * sizeof(float),
                [ResidencyAccount.Activations] = GiB,
            },
            HeadroomBytes = 4 * GiB,
        };
        return new StreamedTextMemory(Context.Name, Context.Family, demand, Stored);
    }

    private static readonly PinnedTextRelease Release = new(
        "zai-org/GLM-5.4 e123c58",
        Config: "373d86231c3e19337c4bb57c3482efc528404b27e43b3335ef8f583d6718fd1f",
        Tokenizer: "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
        Template: "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4",
        Index: "2a3cb217dc1bd208fdd2425f35a2ab1fb01b71d707a761fc976790dea73a3def",
        Inventory: "5125c3168e7f7ca6e1e09043ba67d823dfbc6210bcdcee1e77a5362157704e5b",
        PayloadBytes: 780_221_386_756, ShardedBytes: Stored, ShardCount: 282,
        TokenizerConfig: "1bcaf12d1c8d92dbeda0c41c93de2907f2f4053a0e3029fc2ceffd09dee8dd81", AdviseRandom: true);

    /// <summary>Checks the release pins and the exact weight inventory before replacing a loaded model.</summary>
    internal static VerifiedTextCheckpoint RequireRelease(string directory, CancellationToken cancel = default) => Release.Open(directory, cancel);
}
