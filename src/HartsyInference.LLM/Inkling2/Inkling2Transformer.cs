using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Generation.Speculation;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using static HartsyInference.LLM.Inkling2.Inkling2Ops;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Inkling 2's prelude, recurrent message bank and coda. Borrows weights and the projection backend.</summary>
public sealed class Inkling2Transformer : IGenerationModel, ISequenceDraft
{
    // Amortize expert uploads over a full prompt batch. The sliding ring reserves this much write-ahead space.
    internal const int CudaChunkSize = 512, HostChunkSize = 64;
    private int ChunkSize => OutputBackend.Device.IsCuda ? CudaChunkSize : HostChunkSize;
    private readonly Inkling2Layer[] _layers;
    private readonly IReadOnlyDictionary<string, Tensor> _weights;
    private readonly Tensor _embed, _embedNorm, _head, _norm, _query;
    private int _disposed;

    internal Inkling2Transformer(Inkling2Config config, IReadOnlyDictionary<string, Tensor> weights, IBackend backend)
    {
        config.Validate();
        Config = config;
        _weights = weights;
        OutputBackend = backend;
        Capabilities = new GenerationCapabilities
        {
            CanSkipFinalForward = true, MaxPrefillChunk = ChunkSize, SupportsSpeculation = true,
            MaxSpeculativeDepth = Inkling2Sequence.DraftLimit,
        };
        int h = config.HiddenSize;
        Info = new GenerationModelInfo(Inkling2Config.Architecture, config.VocabSize, h, config.Sliding.Length, config.MaxContext);
        _embed = Weight(weights, "token_embd.weight", config.PaddedVocabSize, h);
        _embedNorm = Weight(weights, "token_embd_norm.weight", h);
        _head = Weight(weights, "output.weight", config.PaddedVocabSize, h);
        _norm = Weight(weights, "output_norm.weight", h);
        _query = Weight(weights, "output_res_query.weight", h);
        _layers = new Inkling2Layer[config.Sliding.Length];
        try
        {
            for (int i = 0; i < _layers.Length; i++) _layers[i] = new Inkling2Layer(i, config, weights);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public Inkling2Config Config { get; }
    internal Tensor Embedding => _embed;
    internal Tensor EmbeddingNorm => _embedNorm;
    internal Tensor Head => _head;
    internal Func<Inkling2Transformer, IInkling2Draft?>? DraftFactory { get; set; }
    public GenerationModelInfo Info { get; }
    public GenerationCapabilities Capabilities { get; }
    public IBackend OutputBackend { get; }

    ISpeculativeDraftProvider? ISequenceDraft.OpenDraft(ISequenceState state)
    {
        Inkling2Sequence seq = (Inkling2Sequence)state;
        if (seq.Loops != Config.Passes) return null;
        seq.Draft = DraftFactory?.Invoke(this);
        return seq.Draft is null ? null : seq;
    }

    /// <summary>Gathers and normalizes text rows before any image embeddings replace them.</summary>
    public void EmbedLookup(Tensor output, ReadOnlySpan<int> tokenIds)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        int h = Config.HiddenSize;
        if (output.DType != DType.F32 || output.ElementCount != (long)tokenIds.Length * h)
            throw new ArgumentException("Expected one F32 embedding row per token.", nameof(output));
        Span<float> rows = output.AsSpan<float>();
        for (int i = 0; i < tokenIds.Length; i++)
        {
            int id = tokenIds[i];
            if ((uint)id >= (uint)Config.VocabSize) throw new ArgumentOutOfRangeException(nameof(tokenIds));
            using Tensor row = _embed.SliceRows(id, 1);
            using Tensor? cast = row.DType.IsQuantized ? GgufDequantizer.Dequantize(row, DType.F32)
                : row.DType == DType.F32 ? null : row.CastTo(DType.F32);
            (cast ?? row).AsReadOnlySpan<float>().CopyTo(rows.Slice(i * h, h));
        }
        HostMath.RmsNormRows(rows, _embedNorm.AsReadOnlySpan<float>(), h, Config.Epsilon);
    }

    public ISequenceState CreateSequenceState(SequenceStateOptions options)
    {
        if (options.Pool is not null) throw new NotSupportedException("Inkling 2 uses its own sliding K/V and convolution state.");
        return new Inkling2Sequence(Config, options.MaxSequenceTokens, Config.ResolveLoops(options.Loops), ChunkSize);
    }

    // The driver may truncate a retained prefix arbitrarily. A convolution ring cannot serve an earlier prefix.
    public bool AcceptsRetainedState(ISequenceState state, in SequenceStateOptions options) => false;

    public Tensor Prefill(in PrefillChunk chunk, ISequenceState state) => Prefill(chunk, state, CancellationToken.None);

    public Tensor Prefill(in PrefillChunk chunk, ISequenceState state, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        cancel.ThrowIfCancellationRequested();
        if (state is not Inkling2Sequence seq || !ReferenceEquals(seq.Config, Config))
            throw new ArgumentException("Expected this Inkling 2 model's sequence state.", nameof(state));
        int rows = chunk.TokenIds.Length, h = Config.HiddenSize;
        seq.Check(chunk.PosStart, rows);
        if (chunk.Embeds is { } embeds && (embeds.DType != DType.F32 || embeds.Shape != new TensorShape(1, rows, h)))
            throw new ArgumentException("Inkling 2 expects spliced F32 [1, tokens, hidden] embeddings.", nameof(chunk));
        using IDisposable? protectedPrefix = seq.ProtectPrefix(rows);
        Tensor result = new(new TensorShape(1, chunk.LastRowOnly ? 1 : rows, h), DType.F32);
        try
        {
            for (int offset = 0; offset < rows; offset += ChunkSize)
            {
                int count = Math.Min(ChunkSize, rows - offset);
                using Tensor input = new(new TensorShape(count, h), DType.F32);
                if (chunk.Embeds is { } source)
                    source.AsReadOnlySpan<float>().Slice(offset * h, count * h).CopyTo(input.AsSpan<float>());
                else EmbedLookup(input, chunk.TokenIds.Span.Slice(offset, count));
                Span<float> target = !chunk.LastRowOnly ? result.AsSpan<float>().Slice(offset * h, count * h)
                    : offset + count == rows ? result.AsSpan<float>() : default;
                RunChunk(seq, input, chunk.PosStart + offset, target, cancel);
            }
            seq.Commit(rows);
            return result;
        }
        catch
        {
            if (seq.Length == 0) seq.Reset();
            result.Dispose();
            throw;
        }
    }

    private void RunChunk(Inkling2Sequence seq, Tensor input, int start, Span<float> target, CancellationToken cancel)
    {
        Inkling2Config c = Config;
        int nBlocks = (c.Sliding.Length - 1) / c.BlockSize + 1, preBlocks = c.CoreStart / c.BlockSize;
        int bankSize = (c.CoreEnd - c.CoreStart) / c.BlockSize;
        Tensor[] storage = new Tensor[nBlocks + bankSize];
        IInkling2Draft? draft = seq.Draft;
        Tensor[] taps = draft is null ? [] : new Tensor[draft.TargetLayers.Length];
        int visit = 0;
        using Tensor a = new(input.Shape, DType.F32);
        using Tensor b = new(input.Shape, DType.F32);
        using Tensor prelude = new(input.Shape, DType.F32);
        using Tensor final = new(input.Shape, DType.F32);
        try
        {
            for (int i = 0; i < storage.Length; i++) storage[i] = new Tensor(input.Shape, DType.F32);
            for (int i = 0; i < taps.Length; i++) taps[i] = new Tensor(input.Shape, DType.F32);
            Span<Tensor> blocks = storage.AsSpan(0, nBlocks), bank = storage.AsSpan(nBlocks);
            Tensor cur = input;
            int blockCount = 0;
            for (int layer = 0; layer < _layers.Length; layer++)
            {
                if (layer == c.CoreStart)
                {
                    cur.AsReadOnlySpan<float>().CopyTo(prelude.AsSpan<float>());
                    for (int pass = 0; pass < seq.Loops; pass++)
                    {
                        if (pass != 0)
                        {
                            // The first core boundary recorded the prelude itself. Only later blocks send messages.
                            for (int j = 0; j < bankSize - 1; j++)
                                blocks[preBlocks + 1 + j].AsReadOnlySpan<float>().CopyTo(bank[j].AsSpan<float>());
                            using Tensor last = Normalize(cur);
                            last.AsReadOnlySpan<float>().CopyTo(bank[^1].AsSpan<float>());
                            cur = prelude;
                            blockCount = preBlocks;
                        }
                        for (int p = c.CoreStart; p < c.CoreEnd; p++)
                        {
                            int slot = pass == 0 ? p : _layers.Length + (pass - 1) * (c.CoreEnd - c.CoreStart) + p - c.CoreStart;
                            Step(p, slot, pass == 0 ? default : bank);
                        }
                    }
                    layer = c.CoreEnd - 1;
                }
                else Step(layer, layer, default);
            }
            if (!target.IsEmpty || draft is not null)
            {
                using Tensor normalized = Normalize(cur);
                Mix(final, blocks[..blockCount], normalized, _query, 0);
                HostMath.RmsNormRows(final.AsSpan<float>(), _norm.AsReadOnlySpan<float>(), c.HiddenSize, c.Epsilon);
                if (draft is not null)
                {
                    Capture(final);
                    draft.Append(taps, start);
                }
                if (!target.IsEmpty) final.AsReadOnlySpan<float>()[^target.Length..].CopyTo(target);
            }
            for (int i = 0; i < c.Visits(seq.Loops); i++) seq[i].Advance();

            void Capture(Tensor source)
            {
                for (int i = 0; i < taps.Length; i++)
                    if (draft!.TargetLayers[i] == visit) source.AsReadOnlySpan<float>().CopyTo(taps[i].AsSpan<float>());
                visit++;
            }

            void Step(int layer, int slot, ReadOnlySpan<Tensor> messages)
            {
                cancel.ThrowIfCancellationRequested();
                if (draft is not null) Capture(cur);
                Tensor next = ReferenceEquals(cur, a) ? b : a;
                bool boundary = layer % c.BlockSize == 0;
                _layers[layer].Forward(OutputBackend, seq[slot], start, cur, next, storage.AsSpan(0, nBlocks), blockCount, boundary, messages, cancel);
                if (boundary) blockCount++;
                cur = next;
            }
        }
        finally
        {
            foreach (Tensor? t in storage) t?.Dispose();
            foreach (Tensor? t in taps) t?.Dispose();
        }
    }

    public Tensor DecodeBatch(ReadOnlySpan<int> tokenIds, ISequenceState[] states)
    {
        if (states.Length != 1 || tokenIds.Length != 1) throw new NotSupportedException("Inkling 2 decodes one sequence at a time.");
        return Prefill(new PrefillChunk(tokenIds.ToArray(), states[0].Length), states[0]);
    }

    public Tensor ProjectLogits(Tensor hidden, int rows)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        if (hidden.DType != DType.F32 || hidden.Shape != new TensorShape(1, rows, Config.HiddenSize))
            throw new ArgumentException("Expected a batch of Inkling 2 hidden states.", nameof(hidden));
        using Tensor flat = hidden.Reshape(new TensorShape(rows, Config.HiddenSize));
        using Tensor padded = Linear(OutputBackend, flat, _head);
        Tensor result = new(new TensorShape(1, rows, Config.VocabSize), DType.F32);
        ReadOnlySpan<float> logits = padded.AsReadOnlySpan<float>();
        Span<float> output = result.AsSpan<float>();
        float cap = Config.LogitCap;
        for (int row = 0; row < rows; row++)
        {
            ReadOnlySpan<float> source = logits.Slice(row * Config.PaddedVocabSize, Config.VocabSize);
            Span<float> dest = output.Slice(row * Config.VocabSize, Config.VocabSize);
            if (cap == 0) source.CopyTo(dest);
            else for (int i = 0; i < dest.Length; i++) dest[i] = cap * MathF.Tanh(source[i] / cap);
        }
        return result;
    }

    public IEnumerable<Tensor> EnumerateWeights(bool includeRedundantSplits) => _weights.Values;

    // Prioritize dense projections, then whole banks in the repeated core. Contiguous views let the backend upload
    // one bank per allocation. Leave other experts on demand, including native banks that require conversion.
    internal void PreloadProjections()
    {
        IBackend backend = OutputBackend;
        long headroom = Math.Max(0, EngineKnobs.PreloadHeadroomMb.Value) << 20;
        long budget = backend.FreeMemoryBytes() - headroom;
        List<Tensor> dense = [];
        foreach ((string name, Tensor weight) in _weights)
        {
            if (!Inkling2LanguageModel.IsDeviceProjection(name)) continue;
            long bytes = Tensor.ComputeByteSize(weight.Shape, weight.DType);
            if (bytes > budget) continue;
            dense.Add(weight);
            budget -= bytes;
        }
        backend.PreloadWeights(dense);
        for (int i = Config.CoreStart; i < Config.CoreEnd && Config.Passes > 1; i++)
        {
            IReadOnlyList<Tensor>[] groups = _layers[i].ExpertGroups;
            if (groups.Any(g => g.Count == 0 || (g[0].DType.IsQuantized && !backend.SupportsResidentQuant(g[0])))) continue;
            long bytes = groups.Sum(g => Tensor.ComputeByteSize(g[0].Shape, g[0].DType) * g.Count);
            if (bytes > backend.FreeMemoryBytes() - headroom) break;
            backend.PreloadWeightGroups(groups);
        }
    }

    public long EstimateSequenceBytes(int contextTokens)
    {
        Inkling2Config c = Config;
        long bytes = 0;
        for (int i = 0; i < _layers.Length; i++)
        {
            int count = i >= c.CoreStart && i < c.CoreEnd ? c.Passes : 1;
            int rows = c.Sliding[i] ? Math.Min(contextTokens, c.Window + ChunkSize + Inkling2Sequence.DraftLimit) : contextTokens;
            int history = c.ConvSize - 1 + Inkling2Sequence.DraftLimit;
            bytes += count * sizeof(float) * (2L * rows * c.KvWidth + 4L * history * (c.KvWidth + c.HiddenSize));
        }
        return bytes;
    }

    public CapacitySnapshot Capacity()
    {
        (long free, long total) = OutputBackend.GetVramInfo();
        return new CapacitySnapshot(free, total);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (Inkling2Layer? layer in _layers) layer?.Dispose();
    }
}
