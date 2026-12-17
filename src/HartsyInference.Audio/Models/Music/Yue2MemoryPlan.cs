using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Audio.Models.Music;

/// <summary>What a YuE2 request asks of the device beside its weights, per stage. Everything here follows from the config and the request's token counts.</summary>
/// <param name="PromptPrefixTokens">Tokens the score pass starts from: the instruction, style and lyrics, with no score yet. Zero when the run plans no score.</param>
/// <param name="ScoreTokens">The score pass's token budget. Zero when the run plans no score.</param>
/// <param name="PrefixTokens">Tokens the semantic pass starts from, the score included. For a run that plans its own score, the longest it can be.</param>
/// <param name="NegativeTokens">The unconditional prefix's length under guidance, or zero when the run is not guided.</param>
/// <param name="RequestedTokens">Codec tokens asked for, before the context trims them.</param>
/// <param name="PrefixDType">Element type of the acoustic attention buffers.</param>
/// <param name="DecodeTileBytes">Device activations of one VAE decode tile; see <c>OobleckVae.TileActivationBytes</c>.</param>
internal readonly record struct Yue2MemoryInputs(int PromptPrefixTokens, int ScoreTokens, int PrefixTokens, int NegativeTokens,
    int RequestedTokens, DType PrefixDType, long DecodeTileBytes);

/// <summary>Bytes a YuE2 run holds on the device beside its weights, by stage; the peaks are the sums the stages can reach together.</summary>
/// <param name="ScoreCache">The score pass's KV cache.</param>
/// <param name="SemanticCaches">The semantic pass's KV caches: two under guidance, since each branch keeps its own.</param>
/// <param name="PrefillCache">The KV cache of one acoustic chunk's prefill.</param>
/// <param name="PrefixBuild">Peak while the chunk's acoustic prefix buffers are built from that cache, which frees it layer by layer as it goes.</param>
/// <param name="FlowPrefix">The chunk's acoustic prefix buffers and RoPE tables, held for the whole solve.</param>
/// <param name="DecodeTile">One VAE decode tile's activations.</param>
/// <remarks>The activations of one transformer forward are not listed: they are covered by the third of the weights that
/// <see cref="HartsyInference.Core.Memory.Vram.StageResidency.ResidentWithinBudget"/> adds on top of them.</remarks>
internal readonly record struct Yue2MemoryEstimate(long ScoreCache, long SemanticCaches, long PrefillCache, long PrefixBuild, long FlowPrefix, long DecodeTile)
{
    /// <summary>The most the language model's stages add to its weights.</summary>
    public long ArWorking => Math.Max(Math.Max(ScoreCache, SemanticCaches), PrefillCache);

    /// <summary>The most the acoustic stage adds to its weights.</summary>
    public long AcousticWorking => Math.Max(PrefixBuild, FlowPrefix);

    /// <summary>What a resident run adds to all the weights together. Its stages do not overlap, but the memory pool keeps a stage's caches reserved after the stage
    /// ends, so the language model's caches are still held when the acoustic stage allocates its own; measured resident peaks sit with the two added, not the larger one.</summary>
    public long ResidentWorking => Math.Max(ArWorking + AcousticWorking, DecodeTile);

    /// <summary>The estimate of a run that starts at <paramref name="from"/>: the caches of the stages it skips are not held.</summary>
    public Yue2MemoryEstimate Resumed(Yue2Stage from) => this with
    {
        ScoreCache = from >= Yue2Stage.Semantic ? 0 : ScoreCache,
        SemanticCaches = from >= Yue2Stage.Acoustic ? 0 : SemanticCaches,
    };

    /// <summary>The peak of a run that holds one stage's weights at a time.</summary>
    public long SequentialPeak(long arWeights, long acousticWeights, long vaeWeights)
        => Math.Max(Math.Max(arWeights + ArWorking, acousticWeights + AcousticWorking), vaeWeights + DecodeTile);
}

/// <summary>Sizes a YuE2 run's caches and buffers from the geometry and the request, the way the pipeline allocates them.</summary>
internal static class Yue2MemoryPlan
{
    /// <summary>The caches and buffers of a run, at their allocated sizes: the KV caches are sized in full up front for prefix plus budget, and the acoustic buffers for the
    /// AR prefix plus the chunk's frames and its two padding frames.</summary>
    public static Yue2MemoryEstimate Estimate(Yue2Config config, Yue2MemoryInputs input)
    {
        ArgumentNullException.ThrowIfNull(config);
        long score = input.ScoreTokens > 0 ? KvBytes(config, input.PromptPrefixTokens + input.ScoreTokens) : 0;

        // The same arithmetic Generate runs: the budget the context leaves behind the longer prefix, then a cache per branch.
        int budget = Yue2Protocol.BudgetForPrefix(input.RequestedTokens, input.PrefixTokens, input.NegativeTokens);
        long semantic = KvBytes(config, input.PrefixTokens + budget)
            + (input.NegativeTokens > 0 ? KvBytes(config, input.NegativeTokens + budget) : 0);

        // One chunk is the most the context holds behind this prefix, or the whole song if that is shorter. Its prefill covers prefix, chunk and the end token.
        int chunk = Math.Max(0, Math.Min(budget, Yue2Protocol.ChunkSize(input.PrefixTokens)));
        int arTokens = input.PrefixTokens + chunk + 1;
        long prefill = KvBytes(config, arTokens);

        int layers = config.Nar.NumHiddenLayers, heads = config.Nar.NumAttentionHeads, headDim = config.Nar.HeadDim;
        long perPrefixToken = 2L * layers * heads * headDim * input.PrefixDType.ComputeByteCount(1);
        long flowBuffers = perPrefixToken * (arTokens + chunk + 2);
        long rope = 2L * (chunk + 2) * headDim * sizeof(float);
        // Staging: each layer widens the AR K and V to full heads in F32 before they are appended.
        long staging = 2L * heads * arTokens * headDim * sizeof(float);
        // Layer by layer the cache gives up a layer as the buffers gain one, so the sum is highest at either end of the copy.
        long build = Math.Max(prefill + flowBuffers / layers, flowBuffers + prefill / layers) + staging + rope;

        return new Yue2MemoryEstimate(score, semantic, prefill, build, flowBuffers + rope, input.DecodeTileBytes);
    }

    private static long KvBytes(Yue2Config config, long tokens)
        => KvCaches.DecodeCacheBytes(config.Ar.NumHiddenLayers, config.Ar.NumKeyValueHeads, config.Ar.HeadDim, tokens);
}
