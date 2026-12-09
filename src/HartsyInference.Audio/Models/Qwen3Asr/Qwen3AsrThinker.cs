using HartsyInference.Audio.Models.QwenOmni;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>A Qwen3-ASR thinker (upstream <c>Qwen3ASRThinkerForConditionalGeneration</c>): the audio tower's rows replace the
/// <c>&lt;|audio_pad|&gt;</c> embeddings of a causal Qwen3 decoder whose head is the vocabulary (recogniser) or the timestamp
/// classes (forced aligner).</summary>
/// <remarks>The decoder is the shared <see cref="GenericTransformer"/>. Positions are the token indices on all three M-RoPE axes
/// (upstream <c>get_rope_index</c> on an unpadded batch of one), which is its plain RoPE.</remarks>
public sealed unsafe class Qwen3AsrThinker : IDisposable
{
    private readonly Qwen3AsrConfig _cfg;
    private readonly Qwen3AsrAudioEncoder _tower;
    private readonly GenericTransformer _text;
    private bool _loaded;
    private int _disposed;

    /// <summary>Creates the thinker without weights; call <see cref="LoadWeights"/>.</summary>
    public Qwen3AsrThinker(Qwen3AsrConfig cfg)
    {
        ArgumentNullException.ThrowIfNull(cfg);
        cfg.Validate();
        _cfg = cfg;
        _tower = new Qwen3AsrAudioEncoder(cfg.Audio);
        _text = new GenericTransformer(cfg.Text);
    }

    /// <summary>The configuration.</summary>
    public Qwen3AsrConfig Config => _cfg;

    /// <summary>The audio tower.</summary>
    public Qwen3AsrAudioEncoder Tower => _tower;

    /// <summary>Loads <c>{prefix}.audio_tower.*</c>, <c>{prefix}.model.*</c> and <c>{prefix}.lm_head.weight</c>; the dictionary's
    /// owner must outlive the thinker. The audio tower holds its matrices in <paramref name="towerMatrixDType"/> (see
    /// <see cref="Qwen3AsrAudioEncoder.LoadWeights"/>; null: F32); the decoder keeps the stored dtype.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "thinker", DType? towerMatrixDType = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ThrowIfDisposed();
        string head = $"{prefix}.lm_head.weight";
        string embed = $"{prefix}.model.embed_tokens.weight";
        RequireShape(weights, head, _cfg.Text.VocabSize, _cfg.Text.HiddenSize);
        RequireShape(weights, embed, _cfg.EmbeddingRows, _cfg.Text.HiddenSize);
        _tower.LoadWeights(weights, $"{prefix}.audio_tower", towerMatrixDType);
        _text.LoadWeights(weights, $"{prefix}.model", head);
        _loaded = true;
    }

    /// <summary>Every weight the thinker reads on the device. The decoder's split q/k/v and gate/up originals are left out unless
    /// <paramref name="includeRedundantSplits"/>: its fused copies serve every forward here, and placing both would hold those
    /// projections twice. A release frees with them included.</summary>
    public IEnumerable<Tensor> EnumerateWeights(bool includeRedundantSplits = false) =>
        _tower.EnumerateWeights().Concat(_text.EnumerateWeights(includeRedundantSplits));

    /// <summary>The audio rows for the first <paramref name="frames"/> columns of <paramref name="mel"/>: <c>[1, N, hidden]</c>.</summary>
    public Tensor EncodeAudio(IBackend backend, Tensor mel, int frames, Qwen3AsrAttentionSpan span)
    {
        RequireLoaded();
        return _tower.Forward(backend, mel, frames, span);
    }

    /// <summary>Head outputs for every position of <paramref name="ids"/> with the audio rows spliced in: <c>[T * head rows]</c>.</summary>
    public float[] Logits(IBackend backend, ReadOnlySpan<int> ids, Tensor audioRows, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        RequireLoaded();
        int t = ids.Length;
        using IKvCache cache = KvCaches.ForDecode(_cfg.Text.NumLayers, _cfg.Text.NumKvHeads, _cfg.Text.HeadDim, t);
        using Tensor embeds = Embed(ids, audioRows);
        using Tensor hidden = _text.ForwardEmbeds(backend, embeds, t, 0, cache, cancel: cancel);
        using Tensor logits = _text.ProjectLogits(backend, hidden, t);
        return new ReadOnlySpan<float>((float*)logits.DataPointer, t * _cfg.Text.VocabSize).ToArray();
    }

    /// <summary>Greedy decoding after <paramref name="prompt"/> until a token of <paramref name="stopIds"/> (not returned) or
    /// <paramref name="maxNewTokens"/> tokens; <paramref name="hitLimit"/> is true when the limit ended it.</summary>
    public int[] Greedy(IBackend backend, ReadOnlySpan<int> prompt, Tensor audioRows, ReadOnlySpan<int> stopIds, int maxNewTokens,
        out bool hitLimit, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxNewTokens, 1);
        RequireLoaded();
        if (_cfg.IsForcedAligner) throw new InvalidOperationException("The forced aligner classifies timestamps; it does not generate.");
        int t = prompt.Length;
        int vocab = _cfg.Text.VocabSize;
        int h = _cfg.Text.HiddenSize;
        List<int> generated = new(Math.Min(maxNewTokens, 256));
        using IKvCache cache = KvCaches.ForDecode(_cfg.Text.NumLayers, _cfg.Text.NumKvHeads, _cfg.Text.HeadDim, t + maxNewTokens);
        int next;
        using (Tensor embeds = Embed(prompt, audioRows))
        using (Tensor hidden = _text.ForwardEmbeds(backend, embeds, t, 0, cache, cancel: cancel))
        using (Tensor last = new(new TensorShape(1, 1, h), DType.F32))
        {
            new ReadOnlySpan<float>((float*)hidden.DataPointer + (long)(t - 1) * h, h).CopyTo(new Span<float>((float*)last.DataPointer, h));
            next = ArgMax(backend, last, vocab);
        }
        hitLimit = true;
        int[] one = new int[1];
        for (int step = 0; step < maxNewTokens; step++)
        {
            if (stopIds.Contains(next))
            {
                hitLimit = false;
                break;
            }
            generated.Add(next);
            if (step == maxNewTokens - 1) break;
            cancel.ThrowIfCancellationRequested();
            one[0] = next;
            using Tensor embed = new(new TensorShape(1, 1, h), DType.F32);
            _text.EmbedLookup(embed, one);
            using Tensor hidden = _text.ForwardEmbeds(backend, embed, 1, t + step, cache, cancel: cancel);
            next = ArgMax(backend, hidden, vocab);
        }
        return [.. generated];
    }

    /// <summary>Index of the largest value, the first on a tie (torch <c>argmax</c>).</summary>
    public static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best]) best = i;
        }
        return best;
    }

    private int ArgMax(IBackend backend, Tensor lastHidden, int vocab)
    {
        using Tensor logits = _text.ProjectLogits(backend, lastHidden, 1);
        return ArgMax(new ReadOnlySpan<float>((float*)logits.DataPointer, vocab));
    }

    private Tensor Embed(ReadOnlySpan<int> ids, Tensor audioRows)
    {
        ArgumentNullException.ThrowIfNull(audioRows);
        int h = _cfg.Text.HiddenSize;
        if (audioRows.DType != DType.F32 || audioRows.ElementCount % h != 0)
            throw new ArgumentException($"Audio rows must be F32 and {h} wide; got {audioRows.Shape} {audioRows.DType}.", nameof(audioRows));
        Tensor embeds = new(new TensorShape(1, ids.Length, h), DType.F32);
        try
        {
            _text.EmbedLookup(embeds, ids);
            QwenOmniProcessor.SpliceAudioRows(ids, _cfg.AudioTokenId, new Span<float>((float*)embeds.DataPointer, ids.Length * h),
                new ReadOnlySpan<float>((float*)audioRows.DataPointer, (int)audioRows.ElementCount), h);
            return embeds;
        }
        catch
        {
            embeds.Dispose();
            throw;
        }
    }

    private static void RequireShape(IReadOnlyDictionary<string, Tensor> weights, string key, int rows, int width)
    {
        if (!weights.TryGetValue(key, out Tensor? t)) throw new InvalidOperationException($"Qwen3-ASR weights lack {key}.");
        if (!t.Shape.Equals(new TensorShape(rows, width)))
            throw new InvalidOperationException($"{key} has shape {t.Shape}, expected [{rows}, {width}].");
    }

    private void RequireLoaded()
    {
        ThrowIfDisposed();
        if (!_loaded) throw new InvalidOperationException("Call LoadWeights first.");
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    /// <summary>Releases the decoder's and the tower's own buffers; the weights stay with their loader.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _text.Dispose();
        _tower.Dispose();
    }
}
