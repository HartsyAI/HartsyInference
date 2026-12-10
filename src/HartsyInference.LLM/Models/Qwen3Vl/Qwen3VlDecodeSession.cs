using HartsyInference.Core.Backends;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>A Qwen3-VL token stream: segments of text and vision blocks are appended one forward at a time, and the KV cache, the
/// next rotary position and the captured hidden states carry across them. A plain request is one segment (the prompt with its
/// images or video) followed by one-token segments (decode steps); a live session appends chunks as they come.</summary>
/// <remarks>
/// <para>Positions follow transformers' <c>get_rope_index</c>: a text token advances all three axes; a vision block's placeholder run
/// (<c>image_token_id</c> or <c>video_token_id</c>) takes <c>(base, base + row, base + col)</c> and the text after it resumes at
/// <c>base + max(rows, cols)</c>. Each segment starts where the last one ended, which is what transformers' cached decode
/// (<c>cache_position + rope_deltas</c>) gives for text and what a single forward over the whole stream gives for vision.</para>
/// <para>A forward cancelled through its token commits nothing and the session stays usable. A forward that throws anything else
/// faults the session, which then refuses further calls, because its cache may no longer match the tokens.</para>
/// <para>A decoder loaded with a layer split (<see cref="Qwen3VlTextDecoder.Placement"/>) runs each stage on its backend, the hidden state handed
/// over through the host, and the head on the last stage; the backend given here then only names where vision rows come from.</para>
/// </remarks>
public sealed class Qwen3VlDecodeSession : IDisposable
{
    private readonly Qwen3VlTextDecoder _decoder;
    private readonly IBackend _backend;
    private readonly LlmPlacement? _placement;
    private readonly Qwen3VlSessionOptions _options;
    private readonly double[] _invFreq;
    private readonly byte[] _pairAxes;
    private readonly int _hidden;
    private FixedKvCache _cache;
    private Tensor? _captured;
    private int _length;
    private int _nextPosition;
    private long _epoch;
    private bool _faulted;
    private int _disposed;

    /// <summary>Creates an empty session; append segments with <see cref="Forward{T}"/>.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A limit is not positive, or the capture index is outside the stack.</exception>
    public Qwen3VlDecodeSession(Qwen3VlTextDecoder decoder, IBackend backend, Qwen3VlSessionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(decoder);
        ArgumentNullException.ThrowIfNull(backend);
        _decoder = decoder;
        _backend = backend;
        _placement = decoder.Placement;
        _options = options ?? new Qwen3VlSessionOptions();
        TransformerConfig text = decoder.Config.Text;
        if (_options.MaxTokens < 1) throw new ArgumentOutOfRangeException(nameof(options), "MaxTokens must be at least 1.");
        if (_options.CaptureHiddenState is int k && (k < 1 || k > text.NumLayers))
            throw new ArgumentOutOfRangeException(nameof(options), k, $"The captured hidden state must be in [1, {text.NumLayers}].");
        _hidden = text.HiddenSize;
        (_invFreq, _) = RopeFrequencyBuilder.Build(text.HeadDim, text.RopeTheta, null, text.MaxPositionEmbeddings);
        _pairAxes = MRopePairAxes.Build([.. decoder.Config.MropeSection], text.HeadDim / 2,
            decoder.Config.MropeInterleaved ? MRopeLayout.Interleaved : MRopeLayout.Sectioned);
        // Never allocate past the cap: the limit is enforced by the token count, not by spare capacity.
        _cache = new FixedKvCache(text.NumLayers, 1, text.NumKvHeads, text.HeadDim, Math.Clamp(_options.InitialCapacity, 1, _options.MaxTokens));
    }

    /// <summary>Tokens the session holds.</summary>
    public int Length => _length;

    /// <summary>The rotary position the next text token takes.</summary>
    public int Position => _nextPosition;

    /// <summary>Where the stream stands now, for a later <see cref="Rewind"/>.</summary>
    public Qwen3VlSessionMark Mark()
    {
        ThrowIfUnusable();
        return new Qwen3VlSessionMark(_length, _nextPosition, _epoch);
    }

    /// <summary>Drops every token after <paramref name="mark"/>: the KV cache, the token count, the next rotary position and the captured rows
    /// return to where they stood. Rows past it are overwritten by the next forward. The rewind starts a new epoch, so marks taken before it
    /// (which may name tokens that are gone or replaced) are refused afterwards.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The mark lies past the stream's current length, or comes from before the last rewind or
    /// reset.</exception>
    public void Rewind(Qwen3VlSessionMark mark)
    {
        ThrowIfUnusable();
        if (mark.Epoch != _epoch)
            throw new ArgumentOutOfRangeException(nameof(mark), $"The mark is from epoch {mark.Epoch}; the session has been rewound or reset since (epoch {_epoch}).");
        if (mark.Length < 0 || mark.Length > _length || mark.Position < 0)
            throw new ArgumentOutOfRangeException(nameof(mark), $"Mark at {mark.Length} tokens; the session holds {_length}.");
        _cache.Truncate(mark.Length);
        _length = mark.Length;
        _nextPosition = mark.Position;
        _epoch++;
    }

    /// <summary>Empties the stream: no tokens, position 0, a new epoch. The cache keeps its capacity.</summary>
    public void Reset() => Rewind(new Qwen3VlSessionMark(0, 0, _epoch));

    /// <summary>Appends one segment, <paramref name="ids"/> with the vision blocks <paramref name="visuals"/> its placeholder runs hold (in
    /// order), and runs <paramref name="read"/> over the final-normed hidden state <c>[1, ids.Length, hidden]</c> of its rows.</summary>
    /// <exception cref="ArgumentException">An empty segment, a placeholder run that does not match its block, or deepstack features that do
    /// not match the config.</exception>
    /// <exception cref="NotSupportedException">The segment would pass <see cref="Qwen3VlSessionOptions.MaxTokens"/>.</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancel"/> fired; nothing was appended and the session is still usable.</exception>
    public T Forward<T>(ReadOnlySpan<int> ids, IReadOnlyList<Qwen3VlVisualFeatures> visuals, Func<Tensor, int, T> read,
        CancellationToken cancel = default)
    {
        ThrowIfUnusable();
        ArgumentNullException.ThrowIfNull(visuals);
        ArgumentNullException.ThrowIfNull(read);
        if (ids.IsEmpty) throw new ArgumentException("A segment needs at least one token.", nameof(ids));
        int t = ids.Length;
        int[] positions = BuildPositions(ids, visuals, _nextPosition, out int nextPosition, out bool[] visualRows);
        EnsureCapacity(_length + t);

        GenericTransformer model = _decoder.Model;
        List<Tensor> owned = [];
        Tensor? pendingCapture = null;
        try
        {
            Tensor embeds = Own(owned, new Tensor(new TensorShape(1, t, _hidden), DType.F32));
            model.EmbedLookup(embeds, ids);
            IReadOnlyList<Tensor?>? addends = null;
            if (visuals.Count > 0)
            {
                SpliceRows(embeds, visualRows, visuals, static v => v.MergedTokens);
                addends = BuildDeepstack(visualRows, visuals, t, owned);
            }
            (Tensor cos, Tensor sin) = MRopeTable.BuildTensors(positions, t, 0, t, _invFreq, 1.0, _pairAxes,
                _decoder.Config.Text.HeadDim, _decoder.Config.Text.HeadDim);
            Own(owned, cos);
            Own(owned, sin);
            Action<int, Tensor>? tap = null;
            if (_options.CaptureHiddenState is int k)
            {
                pendingCapture = new Tensor(new TensorShape(t, _hidden), DType.F32);
                Tensor target = pendingCapture;
                tap = (layer, hidden) =>
                {
                    if (layer != k - 1) return;
                    long bytes = (long)t * _hidden * sizeof(float);
                    unsafe { Buffer.MemoryCopy((void*)hidden.DataPointer, (void*)target.DataPointer, bytes, bytes); }
                };
            }
            MultimodalRope rope = new(cos, sin, null, null, null);
            using Tensor output = _placement is null
                ? model.ForwardEmbeds(_backend, embeds, t, _length, _cache, applyFinalNorm: true, cancel: cancel, layerTap: tap, rope: rope,
                    layerAddends: addends)
                : model.ForwardEmbedsStaged(_placement, embeds, t, _length, _cache, cancel: cancel, layerTap: tap, rope: rope, layerAddends: addends);
            if (pendingCapture is not null) AppendCapture(pendingCapture, t);
            _length += t;
            _nextPosition = nextPosition;
            // Read before the tables are released, so an asynchronous backend never frees them under a queued kernel.
            return read(output, t);
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested)
        {
            throw;   // the forward committed nothing: the cache length still matches the tokens
        }
        catch
        {
            _faulted = true;
            throw;
        }
        finally
        {
            pendingCapture?.Dispose();
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }

    /// <summary>Appends a segment and returns the logits after its last token.</summary>
    public float[] ForwardLogits(ReadOnlySpan<int> ids, IReadOnlyList<Qwen3VlVisualFeatures> visuals, CancellationToken cancel = default) =>
        Forward(ids, visuals, (hidden, t) => VlmDecodeOps.LastLogits(HeadBackend, _decoder.Model, hidden, t), cancel);

    /// <summary>Appends a segment and selects the token after it with <paramref name="sampler"/>.</summary>
    public int ForwardSample(ReadOnlySpan<int> ids, IReadOnlyList<Qwen3VlVisualFeatures> visuals, SamplerChain sampler, List<int> history,
        CancellationToken cancel = default) =>
        Forward(ids, visuals, (hidden, t) => VlmDecodeOps.SampleLast(HeadBackend, _decoder.Model, hidden, t, sampler, history), cancel);

    /// <summary>The backend that holds the final norm and head: the last stage's under a split.</summary>
    private IBackend HeadBackend => _placement?.LastBackend ?? _backend;

    /// <summary>The captured hidden states of tokens <c>[start, start + count)</c> of the stream, row-major <c>[count, hidden]</c>.</summary>
    /// <exception cref="InvalidOperationException">The session was created without <see cref="Qwen3VlSessionOptions.CaptureHiddenState"/>.</exception>
    public float[] CapturedHiddenStates(int start, int count)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_options.CaptureHiddenState is null)
            throw new InvalidOperationException("This session captures no hidden state; set Qwen3VlSessionOptions.CaptureHiddenState.");
        if (start < 0 || count < 0 || start + count > _length)
            throw new ArgumentOutOfRangeException(nameof(start), $"Rows [{start}, {start + count}) of {_length}.");
        if (count == 0) return [];
        return _captured!.AsReadOnlySpan<float>().Slice(start * _hidden, count * _hidden).ToArray();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _cache.Dispose();
        _captured?.Dispose();
    }

    /// <summary>Axis-major M-RoPE positions <c>[3 · ids.Length]</c> for one segment starting at <paramref name="start"/>; both
    /// placeholder ids mark vision rows, one run per block in <paramref name="visuals"/>.</summary>
    internal int[] BuildPositions(ReadOnlySpan<int> ids, IReadOnlyList<Qwen3VlVisualFeatures> visuals, int start, out int nextPosition,
        out bool[] visualRows)
    {
        Qwen3VlConfig config = _decoder.Config;
        int t = ids.Length;
        int[] layout = new int[t];
        visualRows = new bool[t];
        for (int i = 0; i < t; i++)
        {
            // A segment without vision blocks is text: a sampled placeholder id takes a text position, as in transformers' decode.
            bool visual = visuals.Count > 0 && (ids[i] == config.ImageTokenId || ids[i] == config.VideoTokenId);
            visualRows[i] = visual;
            layout[i] = visual ? 1 : 0;
        }
        MRopeImageGrid[] grids = new MRopeImageGrid[visuals.Count];
        for (int v = 0; v < visuals.Count; v++)
        {
            Qwen3VlVisualFeatures block = visuals[v];
            if (block.MergedHeight < 1 || block.MergedWidth < 1)
                throw new ArgumentException($"Vision block {v} has an empty {block.MergedHeight}x{block.MergedWidth} grid.", nameof(visuals));
            grids[v] = new MRopeImageGrid(1, block.MergedHeight, block.MergedWidth);
        }
        int[] positions = MRopePositions.Build(layout, 1, grids, out nextPosition);
        if (start != 0)
        {
            for (int i = 0; i < positions.Length; i++) positions[i] += start;
            nextPosition += start;
        }
        return positions;
    }

    /// <summary>The deepstack addends: per deepstack layer a <c>[1, t, hidden]</c> tensor holding each block's feature on its rows and zero
    /// elsewhere, or null when the config has no deepstack.</summary>
    private IReadOnlyList<Tensor?>? BuildDeepstack(bool[] visualRows, IReadOnlyList<Qwen3VlVisualFeatures> visuals, int t, List<Tensor> owned)
    {
        int layers = _decoder.Config.DeepstackLayers;
        for (int v = 0; v < visuals.Count; v++)
        {
            if (visuals[v].Deepstack.Count != layers)
                throw new ArgumentException($"Vision block {v} carries {visuals[v].Deepstack.Count} deepstack features; the model takes {layers}.", nameof(visuals));
        }
        if (layers == 0) return null;
        Tensor?[] addends = new Tensor?[layers];
        for (int layer = 0; layer < layers; layer++)
        {
            Tensor addend = Own(owned, new Tensor(new TensorShape(1, t, _hidden), DType.F32));
            addend.AsSpan<float>().Clear();
            int at = layer;
            SpliceRows(addend, visualRows, visuals, v => v.Deepstack[at]);
            addends[layer] = addend;
        }
        return addends;
    }

    /// <summary>Writes each block's <c>[tokens, hidden]</c> rows (chosen by <paramref name="pick"/>) over the visual rows of
    /// <paramref name="target"/>, blocks in order.</summary>
    private unsafe void SpliceRows(Tensor target, bool[] visualRows, IReadOnlyList<Qwen3VlVisualFeatures> visuals,
        Func<Qwen3VlVisualFeatures, Tensor> pick)
    {
        float* dst = (float*)target.DataPointer;
        long rowBytes = (long)_hidden * sizeof(float);
        int block = 0, within = 0;
        float* src = null;
        for (int s = 0; s < visualRows.Length; s++)
        {
            if (!visualRows[s]) continue;
            if (src is null || within == visuals[block].Tokens)
            {
                if (src is not null) { block++; within = 0; }
                Tensor rows = pick(visuals[block]);
                if (rows.DType != DType.F32 || rows.ElementCount != (long)visuals[block].Tokens * _hidden)
                    throw new ArgumentException($"Vision block {block} must hold F32 [{visuals[block].Tokens}, {_hidden}], got {rows.Shape} {rows.DType}.");
                src = (float*)rows.DataPointer;   // a device tensor syncs to the host here
            }
            Buffer.MemoryCopy(src + (long)within * _hidden, dst + (long)s * _hidden, rowBytes, rowBytes);
            within++;
        }
    }

    private void AppendCapture(Tensor rows, int t)
    {
        int needed = _length + t;
        if (_captured is null || _captured.Shape[0] < needed)
        {
            int capacity = Math.Max(needed, _captured is null ? Math.Max(needed, _cache.Capacity) : (int)_captured.Shape[0] * 2);
            Tensor grown = new(new TensorShape(capacity, _hidden), DType.F32);
            if (_captured is not null)
            {
                _captured.AsReadOnlySpan<float>()[..(_length * _hidden)].CopyTo(grown.AsSpan<float>());
                _captured.Dispose();
            }
            _captured = grown;
        }
        rows.AsReadOnlySpan<float>()[..(t * _hidden)].CopyTo(_captured.AsSpan<float>().Slice(_length * _hidden));
    }

    /// <summary>Grows the cache (doubling, copied on the device) so it holds <paramref name="needed"/> tokens.</summary>
    private void EnsureCapacity(int needed)
    {
        if (needed > _options.MaxTokens)
            throw new NotSupportedException($"The session would hold {needed} tokens, past its limit of {_options.MaxTokens}; start a new session.");
        if (needed <= _cache.Capacity) return;
        int capacity = Math.Min(_options.MaxTokens, Math.Max(needed, _cache.Capacity * 2));
        FixedKvCache grown = _cache.CopyWithCapacity(capacity);
        // The copy is queued on each layer's device; the old buffers must outlive it.
        if (_placement is null) _backend.Sync();
        else foreach (IBackend stage in _placement.Stages.Select(s => s.Backend).Distinct()) stage.Sync();
        _cache.Dispose();
        _cache = grown;
    }

    private static Tensor Own(List<Tensor> owned, Tensor tensor)
    {
        owned.Add(tensor);
        return tensor;
    }

    private void ThrowIfUnusable()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_faulted) throw new InvalidOperationException("An earlier forward failed part-way, so the session's cache no longer matches its tokens; start a new session.");
    }
}
