using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>The language trunk of Dexter-1: a Qwen3.5 text model (gated delta-net layers with a full-attention layer after every third)
/// that reads a prefix of embeddings, rotated by three-axis positions, and returns the final hidden state of every slot. The prefix is one causal
/// sequence, so a step is one pass with fresh state; nothing is carried to the next step.</summary>
public sealed class DexterTrunk : IDisposable
{
    /// <summary>Prefix of the trunk's tensors inside a Dexter checkpoint.</summary>
    public const string LanguagePrefix = "model.vlm_with_expert.vlm.model.language_model";

    private readonly Qwen35Model _model;
    private int _disposed;

    private DexterTrunk(Qwen35Model model) => _model = model;

    /// <summary>Hidden size of the trunk.</summary>
    public int Hidden => _model.DModel;

    /// <summary>Longest prefix the trunk takes.</summary>
    public int MaxLength => _model.ContextCapacity;

    /// <summary>Builds the trunk from the checkpoint's tensors. The tensors must outlive the trunk.</summary>
    /// <param name="weights">The checkpoint, keyed as in the file.</param>
    /// <param name="config">The checkpoint's <c>text_config</c>.</param>
    /// <param name="maxLength">Longest prefix to make room for.</param>
    /// <exception cref="InvalidDataException">The checkpoint lacks a tensor the trunk reads.</exception>
    public static DexterTrunk FromWeights(IReadOnlyDictionary<string, Tensor> weights, Qwen35HfConfig config, int maxLength)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxLength, 1);
        if (config.IsMoe)
        {
            throw new InvalidDataException("A Dexter-1 trunk is dense; this config declares experts.");
        }
        if (!weights.ContainsKey($"{LanguagePrefix}.embed_tokens.weight"))
        {
            throw new InvalidDataException($"The checkpoint has no '{LanguagePrefix}.embed_tokens.weight'; it is not a Dexter-1 checkpoint.");
        }
        return new DexterTrunk(Qwen35Model.FromHuggingFace(weights, config, maxLength, LanguagePrefix, lmHeadKey: null));
    }

    /// <summary>The embeddings of <paramref name="ids"/> from the token table: <c>[ids.Count, hidden]</c> row-major values.</summary>
    /// <exception cref="ArgumentOutOfRangeException">An id is outside the vocabulary.</exception>
    public float[] EmbedText(IReadOnlyList<int> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Count == 0)
        {
            return [];
        }
        using Tensor rows = new(new TensorShape(1, ids.Count, Hidden), DType.F32);
        _model.EmbedLookup(rows, ids);
        return rows.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>The final hidden states of every slot of <paramref name="layout"/>: <c>[1, layout.Length, hidden]</c>, after the final norm,
    /// owned by the caller.</summary>
    /// <param name="embeddings">The prefix's embeddings, <c>[1, layout.Length, hidden]</c>, from <see cref="DexterPrefixEmbedding.Gather"/>.</param>
    public Tensor Run(IBackend backend, Tensor embeddings, DexterPrefixLayout layout)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(embeddings);
        ArgumentNullException.ThrowIfNull(layout);
        if (layout.Length > MaxLength)
        {
            throw new ArgumentException($"The prefix has {layout.Length} slots; the trunk was built for {MaxLength}.", nameof(layout));
        }
        if (embeddings.DType != DType.F32 || embeddings.ElementCount != (long)layout.Length * Hidden)
        {
            throw new ArgumentException($"Embeddings must be F32 [1, {layout.Length}, {Hidden}].", nameof(embeddings));
        }
        _model.ResetState();
        (Tensor cos, Tensor sin) = _model.BuildMultimodalRope(layout.Positions, layout.Length, 0, layout.Length);
        using (cos)
        using (sin)
        {
            return _model.ForwardEmbedsHidden(backend, embeddings, layout.Length, cos, sin);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _model.Dispose();
        }
    }
}
