using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.Audio.Models.Music;

/// <summary>One of the two causal Qwen3.5 text encoders of the ACE Music V1 Flash flow stage. Its token table stays on the host.</summary>
/// <remarks>Follows <c>acemusic/backend/pytorch/dit.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).</remarks>
public sealed class AceFlashTextEncoder : IDisposable
{
    private readonly Qwen35Model _trunk;

    private AceFlashTextEncoder(Qwen35Model trunk, int limit)
    {
        _trunk = trunk;
        Limit = limit;
    }

    /// <summary>Tokens it reads; the rest of a longer text is dropped, as upstream drops it.</summary>
    public int Limit { get; }

    /// <summary>Builds the encoder from a checkpoint's tensors, which must outlive it.</summary>
    /// <param name="prefix">Where <c>embed_tokens.weight</c> and <c>norm.weight</c> are.</param>
    /// <param name="layers">Where the layers are: <paramref name="prefix"/> in the ComfyUI file, <c>{prefix}.transformer</c> in the release.</param>
    public static AceFlashTextEncoder Load(IReadOnlyDictionary<string, Tensor> weights, string prefix, string layers, int limit)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(limit);
        Dictionary<string, Tensor> trunk = AceFlashFlowModel.Under(weights, $"{layers}.layers.", "text.layers.");
        foreach (string name in (string[])["embed_tokens.weight", "norm.weight"])
        {
            trunk[$"text.{name}"] = weights.TryGetValue($"{prefix}.{name}", out Tensor? t) ? t : throw new KeyNotFoundException($"The ACE Music V1 Flash checkpoint has no tensor '{prefix}.{name}'.");
        }
        Qwen35HfConfig config = Qwen35HfConfig.FromWeights(trunk, "text") with { TieWordEmbeddings = false };
        return new AceFlashTextEncoder(Qwen35Model.FromHuggingFace(trunk, config, limit, "text", lmHeadKey: null), limit);
    }

    /// <summary>Every tensor the backend multiplies with.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _trunk.EnumerateWeights();

    /// <summary>The last hidden state of every token after the final norm, <c>[1, tokens, 1024]</c>. The caller owns it.</summary>
    public Tensor Encode(IBackend backend, IReadOnlyList<int> ids)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(ids);
        int count = Math.Min(ids.Count, Limit);
        if (count == 0) throw new ArgumentException("A condition has at least one token.", nameof(ids));
        using Tensor rows = new(new TensorShape(1, count, _trunk.DModel), DType.F32);
        _trunk.EmbedLookup(rows, [.. ids.Take(count)]);
        _trunk.ResetState();
        return _trunk.ForwardEmbedsHidden(backend, rows, count);
    }

    public void Dispose() => _trunk.Dispose();
}
