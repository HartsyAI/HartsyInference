using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Generation;

/// <summary>Adapts a <see cref="GenericTransformer"/> whose stack runs <see cref="TransformerConfig.LoopCount"/> times per token (Nanbeige4.3-3B) to <see cref="IGenerationModel"/>: a sequence's cache holds
/// one key/value slot per layer and visit, and prefill and decode run <see cref="GenericTransformer.ForwardLooped"/>.</summary>
/// <remarks>Eager decode only: no CUDA-graph step, batched verify or speculation exists for a looped stack, so a decode round costs one launch sequence per layer and visit. Several sequences in a
/// decode round run one after another. Does not own the wrapped transformer or backend: <see cref="Dispose"/> releases nothing.</remarks>
public sealed class LoopedStackModel : IGenerationModel
{
    private readonly GenericTransformer _transformer;
    private readonly IBackend _backend;
    private readonly int _slots;

    /// <inheritdoc/>
    public GenerationModelInfo Info { get; }

    /// <inheritdoc/>
    public GenerationCapabilities Capabilities { get; } = new();

    /// <inheritdoc/>
    public IBackend OutputBackend => _backend;

    /// <summary>Wraps <paramref name="transformer"/> on <paramref name="backend"/>; <paramref name="preloadWeights"/> uploads every weight that fits, headroom-guarded.</summary>
    /// <exception cref="ArgumentException">The transformer's stack does not loop.</exception>
    public LoopedStackModel(GenericTransformer transformer, IBackend backend, bool preloadWeights = false)
    {
        ArgumentNullException.ThrowIfNull(transformer);
        ArgumentNullException.ThrowIfNull(backend);
        TransformerConfig cfg = transformer.Config;
        if (cfg.LoopCount < 2) throw new ArgumentException("The stack runs once; wrap it in GenericTransformerModel.", nameof(transformer));
        _transformer = transformer;
        _backend = backend;
        _slots = cfg.NumLayers * cfg.LoopCount;
        // The slot count stands in for the layer count, so a cache or pool sized from the model's info holds every visit.
        Info = new GenerationModelInfo(cfg.Architecture ?? nameof(GenericTransformer), cfg.VocabSize, cfg.HiddenSize, _slots, cfg.MaxPositionEmbeddings);
        if (preloadWeights) PreloadDecodeWeights();
    }

    /// <inheritdoc/>
    public ISequenceState CreateSequenceState(SequenceStateOptions options)
    {
        if (options.Pool is not null)
        {
            if (options.Pool.NumLayers < _slots)
                throw new ArgumentException($"The KV pool has {options.Pool.NumLayers} layers; a looped stack needs {_slots} (layers × loops).", nameof(options));
            return new PagedKvCache(options.Pool, options.MaxSequenceTokens);
        }
        TransformerConfig cfg = _transformer.Config;
        DType kvDtype = KvCaches.F16For(_backend) ? DType.F16 : DType.F32;
        return new FixedKvCache(_slots, 1, cfg.NumKvHeads, cfg.HeadDim, options.MaxSequenceTokens, kvDtype);
    }

    /// <inheritdoc/>
    public ISequenceState? ResizeSequenceState(ISequenceState state, int capacity) =>
        state is FixedKvCache cache ? cache.CopyWithCapacity(capacity) : null;

    /// <inheritdoc/>
    public Tensor Prefill(in PrefillChunk chunk, ISequenceState state) => Prefill(chunk, state, CancellationToken.None);

    /// <inheritdoc/>
    public Tensor Prefill(in PrefillChunk chunk, ISequenceState state, CancellationToken cancel)
    {
        IKvCache cache = AsKvCache(state);
        ReadOnlySpan<int> tokenIds = chunk.TokenIds.Span;
        int t = tokenIds.Length;
        Tensor hidden;
        if (chunk.Embeds is not null)
        {
            hidden = _transformer.ForwardLooped(_backend, chunk.Embeds, t, chunk.PosStart, cache, cancel);
        }
        else
        {
            using Tensor embeds = new(new TensorShape(1, t, Info.HiddenSize), DType.F32);
            _transformer.EmbedLookup(embeds, tokenIds);
            hidden = _transformer.ForwardLooped(_backend, embeds, t, chunk.PosStart, cache, cancel);
        }
        if (!chunk.LastRowOnly || t <= 1) return hidden;
        // Sampling reads one row: slice before the head projection so it runs at t = 1.
        Tensor lastHidden = new(new TensorShape(1, 1, Info.HiddenSize), DType.F32);
        if (!_backend.TryGatherRowsResident(lastHidden, hidden, [t - 1]))
            _backend.GatherRows(lastHidden, hidden, [t - 1]);
        hidden.Dispose();
        return lastHidden;
    }

    /// <inheritdoc/>
    public Tensor DecodeBatch(ReadOnlySpan<int> tokenIds, ISequenceState[] states)
    {
        int n = tokenIds.Length;
        if (states.Length != n) throw new ArgumentException($"{n} tokens for {states.Length} sequence states.");
        List<Tensor> rows = new(n);
        try
        {
            for (int b = 0; b < n; b++)
            {
                IKvCache cache = AsKvCache(states[b]);
                using Tensor embed = new(new TensorShape(1, 1, Info.HiddenSize), DType.F32);
                _transformer.EmbedLookup(embed, tokenIds.Slice(b, 1));
                rows.Add(_transformer.ForwardLooped(_backend, embed, 1, cache.CurrentLength, cache));
            }
            if (n == 1) return rows[0];
            Tensor joined = new(new TensorShape(1, n, Info.HiddenSize), DType.F32);
            _backend.Concat(joined, [.. rows], dim: 1);
            foreach (Tensor row in rows) row.Dispose();
            rows.Clear();
            return joined;
        }
        catch
        {
            foreach (Tensor row in rows) row.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public Tensor ProjectLogits(Tensor hidden, int rows) => _transformer.ProjectLogits(_backend, hidden, rows);

    /// <inheritdoc/>
    public IEnumerable<Tensor> EnumerateWeights(bool includeRedundantSplits) => _transformer.EnumerateWeights(includeRedundantSplits);

    /// <inheritdoc/>
    public long EstimateSequenceBytes(int contextTokens)
    {
        TransformerConfig cfg = _transformer.Config;
        long elementBytes = KvCaches.F16For(_backend) ? 2 : 4;
        return 2L * _slots * cfg.NumKvHeads * cfg.HeadDim * elementBytes * contextTokens;
    }

    /// <inheritdoc/>
    public CapacitySnapshot Capacity()
    {
        (long free, long total) = _backend.GetVramInfo();
        return new CapacitySnapshot(free, total);
    }

    /// <summary>Releases nothing: the transformer and backend belong to the caller.</summary>
    public void Dispose()
    {
    }

    private static IKvCache AsKvCache(ISequenceState state) =>
        state as IKvCache ?? throw new ArgumentException($"{state.GetType().Name} is not a KV cache.", nameof(state));

    private void PreloadDecodeWeights()
    {
        try
        {
            DecodeWeightPreload.Preload(_backend, _transformer.EnumerateWeights(includeRedundantSplits: false), 2L << 30);
        }
        catch (Exception ex) { Logs.Warning($"weight preload failed (continuing with lazy residency): {ex.Message}"); }
    }
}
