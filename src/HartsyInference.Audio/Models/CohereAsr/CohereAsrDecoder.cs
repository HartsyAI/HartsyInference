using HartsyInference.Audio.Layers.Conformer;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>Cohere Transcribe's decoder: a bridge from the encoder width, then pre-norm layers of causal grouped-query self-attention (per-head query and
/// key norms, rotary positions), cross-attention over the bridged encoder output (per-head norms, no rotary, one key/value head per query head) and a
/// SwiGLU feed-forward, a closing RMS norm and the token embedding reused as the output projection.
///
/// <para>A <see cref="State"/> holds one clip's cross-attention keys and values (projected once) and its self-attention caches; <see cref="Step"/> feeds
/// the prompt or one more token and returns the logits of the last position. Matrices stay BF16 in the mapped checkpoint; norm weights are F32.</para></summary>
public sealed class CohereAsrDecoder : IDisposable
{
    private readonly CohereAsrConfig _config;
    private readonly List<Tensor> _owned = [];
    private readonly Tensor _embedding;
    private readonly Tensor _bridge;
    private readonly Tensor _finalNorm;
    private readonly LayerWeights[] _layers;
    private readonly AttentionLayer _selfAttention;
    private readonly AttentionLayer _crossAttention;
    private readonly Tensor _ropeCos;
    private readonly Tensor _ropeSin;
    private int _disposed;

    /// <summary>Binds the decoder to the checkpoint's tensors, naming the first one that is missing or mis-shaped.</summary>
    public CohereAsrDecoder(CohereAsrConfig config, IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        _config = config;
        const string Family = "Cohere Transcribe decoder";
        const string root = "transf_decoder._decoder";
        int dim = config.DecoderDim;
        int heads = config.DecoderHeads;
        int kvHeads = config.DecoderKvHeads;
        int headDim = config.DecoderHeadDim;
        _embedding = CheckpointTensors.Require(weights, Family, $"{root}.embedding.token_embedding.weight", config.VocabSize, dim);
        _bridge = CheckpointTensors.Require(weights, Family, $"{root}.encoder_bridge.weight", dim, config.EncoderDim);
        _finalNorm = CheckpointTensors.RequireF32(weights, Family, $"{root}.final_norm.weight", _owned, dim);
        _layers = new LayerWeights[config.DecoderLayers];
        for (int i = 0; i < _layers.Length; i++)
        {
            string p = $"{root}.layers.{i}";
            Tensor Matrix(string key, long rows, long columns) => CheckpointTensors.Require(weights, Family, $"{p}.{key}", rows, columns);
            Tensor F32(string key, long length) => CheckpointTensors.RequireF32(weights, Family, $"{p}.{key}", _owned, length);
            _layers[i] = new LayerWeights
            {
                SelfNorm = F32("self_norm.weight", dim),
                SelfQuery = Matrix("self_attention.q_proj.weight", heads * headDim, dim),
                SelfKey = Matrix("self_attention.k_proj.weight", kvHeads * headDim, dim),
                SelfValue = Matrix("self_attention.v_proj.weight", kvHeads * headDim, dim),
                SelfOutput = Matrix("self_attention.o_proj.weight", dim, heads * headDim),
                SelfQueryNorm = F32("self_attention.q_norm.weight", headDim),
                SelfKeyNorm = F32("self_attention.k_norm.weight", headDim),
                CrossNorm = F32("cross_norm.weight", dim),
                CrossQuery = Matrix("cross_attention.q_proj.weight", heads * headDim, dim),
                CrossKey = Matrix("cross_attention.k_proj.weight", heads * headDim, dim),
                CrossValue = Matrix("cross_attention.v_proj.weight", heads * headDim, dim),
                CrossOutput = Matrix("cross_attention.o_proj.weight", dim, heads * headDim),
                CrossQueryNorm = F32("cross_attention.q_norm.weight", headDim),
                CrossKeyNorm = F32("cross_attention.k_norm.weight", headDim),
                FeedForwardNorm = F32("ffn_norm.weight", dim),
                Gate = Matrix("ffn.gate_proj.weight", config.DecoderIntermediate, dim),
                Up = Matrix("ffn.up_proj.weight", config.DecoderIntermediate, dim),
                Down = Matrix("ffn.down_proj.weight", dim, config.DecoderIntermediate),
            };
        }

        _selfAttention = new AttentionLayer(new AttentionLayerConfig { Heads = heads, KvHeads = kvHeads, HeadDim = headDim, ComputeDType = DType.F32 });
        _crossAttention = new AttentionLayer(new AttentionLayerConfig { Heads = heads, KvHeads = heads, HeadDim = headDim, ComputeDType = DType.F32 });
        _ropeCos = new Tensor(new TensorShape(1, config.MaxLength, headDim), DType.F32);
        _ropeSin = new Tensor(new TensorShape(1, config.MaxLength, headDim), DType.F32);
        ConformerRopeTables.Build(_ropeCos, _ropeSin, config.MaxLength, headDim, config.DecoderRopeTheta);
    }

    /// <summary>One clip's decoding state: the cross-attention keys and values of every layer and the growing self-attention caches.</summary>
    public sealed class State : IDisposable
    {
        internal State(Tensor[] crossKeys, Tensor[] crossValues, Tensor[] selfKeys, Tensor[] selfValues)
        {
            CrossKeys = crossKeys;
            CrossValues = crossValues;
            SelfKeys = selfKeys;
            SelfValues = selfValues;
        }

        internal Tensor[] CrossKeys { get; }

        internal Tensor[] CrossValues { get; }

        internal Tensor[] SelfKeys { get; }

        internal Tensor[] SelfValues { get; }

        /// <summary>Tokens already fed.</summary>
        public int Position { get; internal set; }

        /// <summary>Frees the caches.</summary>
        public void Dispose()
        {
            foreach (Tensor[] group in new[] { CrossKeys, CrossValues, SelfKeys, SelfValues })
            {
                foreach (Tensor tensor in group)
                {
                    tensor?.Dispose();
                }
            }
        }
    }

    /// <summary>Projects the encoder output <c>[tokens, encoderDim]</c> into every layer's cross-attention keys and values and allocates the
    /// self-attention caches.</summary>
    public State Start(IBackend backend, Tensor encoderOutput)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(encoderOutput);
        if (encoderOutput.Shape.Rank != 2 || encoderOutput.Shape[1] != _config.EncoderDim)
        {
            throw new HartsyInferenceException($"The decoder takes encoder output [tokens, {_config.EncoderDim}]; got {encoderOutput.Shape}.");
        }

        int tokens = (int)encoderOutput.Shape[0];
        int dim = _config.DecoderDim;
        int heads = _config.DecoderHeads;
        int headDim = _config.DecoderHeadDim;
        int layers = _layers.Length;
        State state = new(new Tensor[layers], new Tensor[layers], new Tensor[layers], new Tensor[layers]);
        Tensor? bridged = null;
        try
        {
            bridged = new Tensor(new TensorShape(tokens, dim), DType.F32);
            backend.Linear(bridged, encoderOutput, _bridge, null);
            TensorShape split = new(1, tokens, heads, headDim);
            TensorShape headMajor = new(1, heads, tokens, headDim);
            for (int i = 0; i < layers; i++)
            {
                using Tensor key = new(split, DType.F32);
                using Tensor keyNormed = new(split, DType.F32);
                using Tensor value = new(split, DType.F32);
                backend.Linear(key, bridged, _layers[i].CrossKey, null);
                backend.RmsNorm(keyNormed, key, _layers[i].CrossKeyNorm, _config.NormEps);
                backend.Linear(value, bridged, _layers[i].CrossValue, null);
                state.CrossKeys[i] = new Tensor(headMajor, DType.F32);
                state.CrossValues[i] = new Tensor(headMajor, DType.F32);
                backend.Permute0213(state.CrossKeys[i], keyNormed, tokens, heads, headDim);
                backend.Permute0213(state.CrossValues[i], value, tokens, heads, headDim);

                TensorShape cache = new(1, _config.DecoderKvHeads, _config.MaxLength, headDim);
                state.SelfKeys[i] = new Tensor(cache, DType.F32);
                state.SelfValues[i] = new Tensor(cache, DType.F32);
                backend.ResidentAllocateKv(state.SelfKeys[i]);
                backend.ResidentAllocateKv(state.SelfValues[i]);
            }
            return state;
        }
        catch
        {
            state.Dispose();
            throw;
        }
        finally
        {
            bridged?.Dispose();
        }
    }

    /// <summary>Feeds <paramref name="tokenIds"/> at the state's position and returns the logits <c>[1, vocab]</c> of the last one, which the caller
    /// disposes.</summary>
    public Tensor Step(IBackend backend, ReadOnlySpan<int> tokenIds, State state)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(state);
        int count = tokenIds.Length;
        if (count == 0)
        {
            throw new ArgumentException("A step needs at least one token.", nameof(tokenIds));
        }
        if (state.Position + count > _config.MaxLength)
        {
            throw new HartsyInferenceException($"The decoder holds {_config.MaxLength} positions; {state.Position + count} were asked for.");
        }

        int dim = _config.DecoderDim;
        int position = state.Position;
        Tensor hidden = Embed(tokenIds);
        Tensor cos = new(new TensorShape(1, count, _config.DecoderHeadDim), DType.F32);
        Tensor sin = new(new TensorShape(1, count, _config.DecoderHeadDim), DType.F32);
        try
        {
            long rowWidth = _config.DecoderHeadDim;
            _ropeCos.AsSpan<float>().Slice((int)(position * rowWidth), (int)(count * rowWidth)).CopyTo(cos.AsSpan<float>());
            _ropeSin.AsSpan<float>().Slice((int)(position * rowWidth), (int)(count * rowWidth)).CopyTo(sin.AsSpan<float>());
            for (int i = 0; i < _layers.Length; i++)
            {
                Tensor afterSelf = SelfAttention(backend, hidden, i, state, cos, sin, count);
                hidden.Dispose();
                Tensor afterCross = CrossAttention(backend, afterSelf, i, state, count);
                afterSelf.Dispose();
                hidden = FeedForward(backend, afterCross, i, count);
                afterCross.Dispose();
            }

            using Tensor normed = new(new TensorShape(count, dim), DType.F32);
            backend.RmsNorm(normed, hidden, _finalNorm, _config.NormEps);
            using Tensor last = new(new TensorShape(1, dim), DType.F32);
            backend.SliceRows(last, normed, count - 1);
            Tensor logits = new(new TensorShape(1, _config.VocabSize), DType.F32);
            backend.Linear(logits, last, _embedding, null);
            state.Position += count;
            return logits;
        }
        finally
        {
            hidden.Dispose();
            cos.Dispose();
            sin.Dispose();
        }
    }

    /// <summary>Every tensor the backend should preload before decoding.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        yield return _embedding;
        yield return _bridge;
        yield return _finalNorm;
        foreach (LayerWeights layer in _layers)
        {
            foreach (Tensor tensor in layer.Enumerate())
            {
                yield return tensor;
            }
        }
    }

    /// <summary>Frees the F32 copies this decoder made; the checkpoint itself stays with its loader.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        foreach (Tensor tensor in _owned)
        {
            tensor.Dispose();
        }
        _owned.Clear();
        _ropeCos.Dispose();
        _ropeSin.Dispose();
    }

    private unsafe Tensor Embed(ReadOnlySpan<int> tokenIds)
    {
        int dim = _config.DecoderDim;
        Tensor hidden = new(new TensorShape(tokenIds.Length, dim), DType.F32);
        Span<float> output = hidden.AsSpan<float>();
        for (int row = 0; row < tokenIds.Length; row++)
        {
            int id = tokenIds[row];
            if ((uint)id >= (uint)_config.VocabSize)
            {
                hidden.Dispose();
                throw new ArgumentOutOfRangeException(nameof(tokenIds), id, $"Token id outside the {_config.VocabSize}-entry vocabulary.");
            }
            if (_embedding.DType == DType.BF16)
            {
                ushort* source = (ushort*)_embedding.DataPointer + (long)id * dim;
                for (int k = 0; k < dim; k++)
                {
                    output[row * dim + k] = BitConverter.UInt32BitsToSingle((uint)source[k] << 16);
                }
            }
            else
            {
                float* source = (float*)_embedding.DataPointer + (long)id * dim;
                for (int k = 0; k < dim; k++)
                {
                    output[row * dim + k] = source[k];
                }
            }
        }
        return hidden;
    }

    private Tensor SelfAttention(IBackend backend, Tensor hidden, int layer, State state, Tensor cos, Tensor sin, int count)
    {
        LayerWeights w = _layers[layer];
        int dim = _config.DecoderDim;
        int heads = _config.DecoderHeads;
        int kvHeads = _config.DecoderKvHeads;
        int headDim = _config.DecoderHeadDim;
        TensorShape queryShape = new(1, count, heads, headDim);
        TensorShape keyShape = new(1, count, kvHeads, headDim);
        using Tensor normed = new(new TensorShape(count, dim), DType.F32);
        using Tensor query = new(queryShape, DType.F32);
        using Tensor key = new(keyShape, DType.F32);
        using Tensor value = new(keyShape, DType.F32);
        using Tensor queryNormed = new(queryShape, DType.F32);
        using Tensor keyNormed = new(keyShape, DType.F32);
        backend.RmsNorm(normed, hidden, w.SelfNorm, _config.NormEps);
        backend.Linear(query, normed, w.SelfQuery, null);
        backend.Linear(key, normed, w.SelfKey, null);
        backend.Linear(value, normed, w.SelfValue, null);
        backend.RmsNorm(queryNormed, query, w.SelfQueryNorm, _config.NormEps);
        backend.RmsNorm(keyNormed, key, w.SelfKeyNorm, _config.NormEps);
        backend.Rotary(RotaryCall.TokenMajor(queryNormed, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
        backend.Rotary(RotaryCall.TokenMajor(keyNormed, cos, sin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));

        Tensor queryHeads = new(new TensorShape(1, heads, count, headDim), DType.F32);
        using Tensor keyHeads = new(new TensorShape(1, kvHeads, count, headDim), DType.F32);
        using Tensor valueHeads = new(new TensorShape(1, kvHeads, count, headDim), DType.F32);
        backend.Permute0213(queryHeads, queryNormed, count, heads, headDim);
        backend.Permute0213(keyHeads, keyNormed, count, kvHeads, headDim);
        backend.Permute0213(valueHeads, value, count, kvHeads, headDim);
        backend.KvCacheAppend(state.SelfKeys[layer], keyHeads, state.Position);
        backend.KvCacheAppend(state.SelfValues[layer], valueHeads, state.Position);

        using Tensor attended = _selfAttention.AttendCachedHeadMajor(backend, queryHeads, state.SelfKeys[layer], state.SelfValues[layer],
            new AttentionCacheView(state.Position + count, state.Position, Causal: true), default, OperandOwnership.Query);
        return Project(backend, hidden, attended, w.SelfOutput, count);
    }

    private Tensor CrossAttention(IBackend backend, Tensor hidden, int layer, State state, int count)
    {
        LayerWeights w = _layers[layer];
        int dim = _config.DecoderDim;
        int heads = _config.DecoderHeads;
        int headDim = _config.DecoderHeadDim;
        TensorShape queryShape = new(1, count, heads, headDim);
        using Tensor normed = new(new TensorShape(count, dim), DType.F32);
        using Tensor query = new(queryShape, DType.F32);
        using Tensor queryNormed = new(queryShape, DType.F32);
        backend.RmsNorm(normed, hidden, w.CrossNorm, _config.NormEps);
        backend.Linear(query, normed, w.CrossQuery, null);
        backend.RmsNorm(queryNormed, query, w.CrossQueryNorm, _config.NormEps);
        Tensor queryHeads = new(new TensorShape(1, heads, count, headDim), DType.F32);
        backend.Permute0213(queryHeads, queryNormed, count, heads, headDim);
        Tensor keys = state.CrossKeys[layer];
        using Tensor attended = _crossAttention.AttendCachedHeadMajor(backend, queryHeads, keys, state.CrossValues[layer],
            new AttentionCacheView((int)keys.Shape[2], 0, Causal: false), default, OperandOwnership.Query);
        return Project(backend, hidden, attended, w.CrossOutput, count);
    }

    /// <summary>Heads back to tokens, the output projection, and the residual add; returns the new hidden state.</summary>
    private Tensor Project(IBackend backend, Tensor residual, Tensor attended, Tensor outputWeight, int count)
    {
        int heads = _config.DecoderHeads;
        int headDim = _config.DecoderHeadDim;
        using Tensor merged = new(new TensorShape(count, heads * headDim), DType.F32);
        using Tensor projected = new(new TensorShape(count, _config.DecoderDim), DType.F32);
        backend.Permute0213(merged, attended, heads, count, headDim);
        backend.Linear(projected, merged, outputWeight, null);
        Tensor sum = new(residual.Shape, DType.F32);
        backend.Add(sum, residual, projected);
        return sum;
    }

    private Tensor FeedForward(IBackend backend, Tensor hidden, int layer, int count)
    {
        LayerWeights w = _layers[layer];
        int dim = _config.DecoderDim;
        TensorShape wide = new(count, _config.DecoderIntermediate);
        using Tensor normed = new(new TensorShape(count, dim), DType.F32);
        using Tensor gate = new(wide, DType.F32);
        using Tensor activated = new(wide, DType.F32);
        using Tensor up = new(wide, DType.F32);
        using Tensor product = new(wide, DType.F32);
        using Tensor down = new(new TensorShape(count, dim), DType.F32);
        backend.RmsNorm(normed, hidden, w.FeedForwardNorm, _config.NormEps);
        backend.Linear(gate, normed, w.Gate, null);
        backend.Silu(activated, gate);
        backend.Linear(up, normed, w.Up, null);
        backend.Mul(product, activated, up);
        backend.Linear(down, product, w.Down, null);
        Tensor sum = new(hidden.Shape, DType.F32);
        backend.Add(sum, hidden, down);
        return sum;
    }

    private sealed class LayerWeights
    {
        public required Tensor SelfNorm { get; init; }
        public required Tensor SelfQuery { get; init; }
        public required Tensor SelfKey { get; init; }
        public required Tensor SelfValue { get; init; }
        public required Tensor SelfOutput { get; init; }
        public required Tensor SelfQueryNorm { get; init; }
        public required Tensor SelfKeyNorm { get; init; }
        public required Tensor CrossNorm { get; init; }
        public required Tensor CrossQuery { get; init; }
        public required Tensor CrossKey { get; init; }
        public required Tensor CrossValue { get; init; }
        public required Tensor CrossOutput { get; init; }
        public required Tensor CrossQueryNorm { get; init; }
        public required Tensor CrossKeyNorm { get; init; }
        public required Tensor FeedForwardNorm { get; init; }
        public required Tensor Gate { get; init; }
        public required Tensor Up { get; init; }
        public required Tensor Down { get; init; }

        public IEnumerable<Tensor> Enumerate() =>
        [
            SelfNorm, SelfQuery, SelfKey, SelfValue, SelfOutput, SelfQueryNorm, SelfKeyNorm, CrossNorm, CrossQuery, CrossKey, CrossValue,
            CrossOutput, CrossQueryNorm, CrossKeyNorm, FeedForwardNorm, Gate, Up, Down,
        ];
    }
}
