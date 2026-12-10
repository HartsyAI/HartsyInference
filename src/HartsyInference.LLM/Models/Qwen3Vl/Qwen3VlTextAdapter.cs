using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>A PEFT-style overlay on a Qwen3-VL text model, applied when <see cref="Qwen3VlTextDecoder"/> loads: the vocabulary cut to its first
/// rows (transformers' <c>resize_token_embeddings</c> to a smaller tokenizer), embedding rows replaced (PEFT trainable tokens) and low-rank deltas
/// carried on projections as <see cref="LowRankAdjunct"/>s, so the base bytes stay as stored and the delta is added to each projection's result,
/// as PEFT runs an unmerged LoRA.</summary>
/// <remarks>
/// <para>A replaced row is rounded to the stored embedding's dtype, as PEFT's <c>TrainableTokensLayer</c> casts its delta to the weight
/// (<c>.to(W)</c>) before <c>index_copy</c>: a BF16 base keeps BF16 rows. Head rows are not replaced.</para>
/// <para>The decoder takes ownership of the adapter: it disposes the delta factors with itself, also when the load fails.</para>
/// </remarks>
public sealed class Qwen3VlTextAdapter : IDisposable
{
    /// <summary>The name a delta on the output head is keyed by.</summary>
    public const string LmHeadKey = "lm_head.weight";

    private static readonly System.Text.RegularExpressions.Regex ProjectionKey =
        new(@"^layers\.\d+\.(self_attn|mlp)\.[a-z_]+_proj\.weight$", System.Text.RegularExpressions.RegexOptions.CultureInvariant);

    private int _disposed;

    /// <summary>When set, the embedding and the head keep only their first rows: the model's vocabulary becomes this size.</summary>
    public int? VocabSize { get; init; }

    /// <summary>Token ids whose embedding rows <see cref="ReplacedTokenRows"/> replaces, in row order.</summary>
    public IReadOnlyList<int> ReplacedTokenIds { get; init; } = [];

    /// <summary>The replacement rows, <c>[ReplacedTokenIds.Count, hidden]</c> row-major F32.</summary>
    public float[] ReplacedTokenRows { get; init; } = [];

    /// <summary>Low-rank deltas by weight name below the text model's prefix (<c>layers.3.self_attn.q_proj.weight</c>), or
    /// <see cref="LmHeadKey"/> for the head. Every name must be a weight of the model; a name that matches nothing is refused at load.</summary>
    public IReadOnlyDictionary<string, LowRankAdjunctTerm> Deltas { get; init; } = new Dictionary<string, LowRankAdjunctTerm>();

    /// <summary>Releases the delta factors.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (LowRankAdjunctTerm term in Deltas.Values)
        {
            term.Down.Dispose();
            term.Up?.Dispose();
        }
    }

    /// <summary>The config with the vocabulary this adapter leaves.</summary>
    /// <exception cref="InvalidDataException">The vocabulary would grow, or a replaced id lies outside it.</exception>
    internal Qwen3VlConfig Apply(Qwen3VlConfig config)
    {
        int vocab = VocabSize ?? config.Text.VocabSize;
        if (vocab < 1 || vocab > config.Text.VocabSize)
            throw new InvalidDataException(
                $"The adapter's vocabulary of {vocab} must be between 1 and the model's {config.Text.VocabSize}; growing it needs initialised rows.");
        if (ReplacedTokenRows.Length != (long)ReplacedTokenIds.Count * config.Text.HiddenSize)
            throw new InvalidDataException(
                $"{ReplacedTokenIds.Count} replaced tokens need as many rows of {config.Text.HiddenSize}; got {ReplacedTokenRows.Length} values.");
        if (ReplacedTokenIds.Distinct().Count() != ReplacedTokenIds.Count || ReplacedTokenIds.Any(id => id < 0 || id >= vocab))
            throw new InvalidDataException($"The replaced token ids must be distinct and below the vocabulary of {vocab}.");
        // Only weights a projection GEMM reads can carry an adjunct; on the embedding or a norm it would be dropped without a word.
        string[] unused = [.. Deltas.Keys.Where(k => k != LmHeadKey && !ProjectionKey.IsMatch(k))];
        if (unused.Length > 0)
            throw new InvalidDataException(
                $"The adapter has deltas on weights no projection multiplies by (only decoder-layer projections and the head take one): {string.Join(", ", unused.Take(5))}.");
        if (config.Text.TieWordEmbeddings && Deltas.ContainsKey(LmHeadKey))
            throw new InvalidDataException("The head is tied to the embedding; a delta on it would also change the embedding.");
        return VocabSize is int n ? config with { Text = config.Text with { VocabSize = n } } : config;
    }

    /// <summary>The embedding with its rows cut and replaced, in its stored dtype, or the head cut; any other weight unchanged. New tensors go
    /// to <paramref name="owned"/>.</summary>
    internal Tensor Reshape(Tensor weight, bool embedding, bool head, int hidden, List<Tensor> owned)
    {
        if (!embedding && !head) return weight;
        Tensor cut = weight;
        if (VocabSize is int n && weight.Shape[0] != n)
        {
            cut = weight.SliceRows(0, n);
            owned.Add(cut);
        }
        if (!embedding || ReplacedTokenIds.Count == 0) return cut;
        Tensor replaced = new(cut.Shape, cut.DType);
        owned.Add(replaced);
        CopyReplacing(cut, replaced, hidden);
        return replaced;
    }

    /// <summary>Attaches the delta named <paramref name="key"/> to <paramref name="stored"/> as a view; the weight itself is returned when no
    /// delta names it.</summary>
    internal Tensor Attach(string key, Tensor stored, List<Tensor> owned)
    {
        if (!Deltas.TryGetValue(key, out LowRankAdjunctTerm? term)) return stored;
        LowRankAdjunct adjunct = new() { Terms = [term] };
        adjunct.Validate(stored.Shape[0], stored.Shape[1], key);
        Tensor view = stored.WithLowRankAdjunct(adjunct);
        owned.Add(view);
        return view;
    }

    private unsafe void CopyReplacing(Tensor source, Tensor target, int hidden)
    {
        long bytes = source.DType.ComputeByteCount(source.ElementCount);
        Buffer.MemoryCopy(source.DataPointer, target.DataPointer, bytes, bytes);
        for (int r = 0; r < ReplacedTokenIds.Count; r++)
        {
            ReadOnlySpan<float> row = ReplacedTokenRows.AsSpan(r * hidden, hidden);
            long at = (long)ReplacedTokenIds[r] * hidden;
            switch (target.DType)
            {
                case var d when d == DType.F32:
                    row.CopyTo(new Span<float>((float*)target.DataPointer + at, hidden));
                    break;
                case var d when d == DType.BF16:
                    ushort* bf = (ushort*)target.DataPointer + at;
                    for (int i = 0; i < hidden; i++) bf[i] = BFloat16Bits.FromFloat(row[i]);
                    break;
                case var d when d == DType.F16:
                    Half* h = (Half*)target.DataPointer + at;
                    for (int i = 0; i < hidden; i++) h[i] = (Half)row[i];
                    break;
                default:
                    throw new NotSupportedException($"Replacing embedding rows of a {target.DType} table is not supported; load a float checkpoint.");
            }
        }
    }
}
