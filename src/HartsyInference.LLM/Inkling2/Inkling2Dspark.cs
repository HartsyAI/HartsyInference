using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Sampling;
using HartsyInference.LLM.Transformer;
using static HartsyInference.LLM.Inkling2.Inkling2Ops;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Inkling 2 DSpark draft. The context holds committed target features, never the masked proposal block.</summary>
public sealed partial class Inkling2Dspark : IInkling2Draft
{
    private const int History = Inkling2Sequence.DraftLimit + 1;
    private readonly Inkling2Config _target;
    private readonly IBackend _backend;
    private readonly IBackend _host = new CpuBackend();
    private readonly Dictionary<string, Tensor> _weights = new(StringComparer.Ordinal);
    private readonly HashSet<Tensor> _owned = [];
    private readonly List<Stage> _stages = [];
    private readonly DraftConfig _cfg;
    private readonly Tensor _embedding, _embedNorm, _head, _masks, _norm, _context, _mix, _mixNorm;
    private readonly Tensor _w1, _joint, _jointBias, _markov, _markovBias;
    private readonly bool _folded;
    private readonly int _rank;
    private IDisposable? _mapping;
    private int _length;
    private int _rollback;
    private bool _disposed;

    internal Inkling2Dspark(string path, Inkling2Config target, IBackend backend, Tensor embedding, Tensor embedNorm, Tensor head)
    {
        _target = target;
        _backend = backend;
        _embedding = embedding;
        _head = head;
        try
        {
            _cfg = ReadWeights(path);
            int hidden = _cfg.Hidden;
            Tensor Get(string key, int rows, int cols = 0) => Weight(_weights, key, rows, cols);
            _embedNorm = _weights.ContainsKey("token_embd_norm.weight") ? Get("token_embd_norm.weight", hidden) : embedNorm;
            _norm = Get("output_norm.weight", hidden);
            _masks = Get("mask_embd.weight", BlockSize - 1, hidden);
            _mix = Get("markov_ctx_mix.weight", TargetLayers.Length);
            _mixNorm = Get("markov_ctx_norm.weight", hidden);
            _context = Own(new Tensor(new TensorShape(History, hidden), DType.F32));
            _folded = _weights.ContainsKey("markov_w2.weight");
            if (!_weights.TryGetValue("markov_w1.weight", out _w1!) || _w1.Shape.Rank != 2 ||
                _w1.Shape[0] < target.VocabSize || _w1.Shape[1] < 1)
                throw new InvalidDataException("Missing or invalid Inkling 2 DSpark token table.");
            _rank = checked((int)_w1.Shape[1]);
            _joint = Get("joint_proj.weight", checked(3 * _rank), checked(2 * (hidden + _rank)));
            _jointBias = Get("joint_proj.bias", 3 * _rank);
            int outputs = _folded ? target.VocabSize : hidden;
            _markov = Get(_folded ? "markov_w2.weight" : "hidden_out.weight", outputs, _rank);
            _markovBias = Get(_folded ? "markov_w2.bias" : "hidden_out.bias", outputs);
            for (int i = 0; i < _cfg.Sliding.Length; i++) _stages.Add(new Stage(this, i));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Zero-based virtual layer inputs. The last index selects the final normalized target hidden state.</summary>
    public int[] TargetLayers => _cfg.Layers;

    /// <summary>The anchor and all following mask positions.</summary>
    public int BlockSize => _cfg.Block;

    // Each target chunk advances the draft before the whole continuation commits. A failed continuation
    // can exceed the eight speculative rows retained by Truncate and overwrite the Markov context ring.
    void IInkling2Draft.SavePrefix(Inkling2Sequence.PrefixBackup backup, int count)
    {
        foreach (Stage stage in _stages) stage.SavePrefix(backup, count);
        backup.Save(_context, _context);
        int length = _length, rollback = _rollback;
        backup.OnRollback(() => (_length, _rollback) = (length, rollback));
    }

    /// <summary>Injects target rows into the draft context and saves the Markov input for rollback.</summary>
    public void Append(ReadOnlySpan<Tensor> taps, int startPosition)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (startPosition != _length || taps.Length != TargetLayers.Length)
            throw new ArgumentException("DSpark target taps must follow the committed prefix.");
        int rows = checked((int)taps[0].Shape[0]), hidden = _cfg.Hidden;
        if (rows <= 0 || rows > _target.MaxContext - _length) throw new ArgumentOutOfRangeException(nameof(taps));
        foreach (Tensor tap in taps)
            if (tap.DType != DType.F32 || tap.Shape != new TensorShape(rows, hidden))
                throw new ArgumentException($"DSpark needs F32 [{rows}, {hidden}] target taps.", nameof(taps));

        using Tensor mix = new(taps[0].Shape, DType.F32);
        using Tensor cos = new(new TensorShape(rows, _cfg.Dim), DType.F32);
        using Tensor sin = new(cos.Shape, DType.F32);
        RopeTables.BuildRope(cos, sin, rows, _length, _cfg.Dim, _cfg.Dim, _cfg.Theta, RopeScaling.None);
        foreach (Stage stage in _stages)
        {
            Mix(mix, taps, stage.Mix, stage.MixNorm);
            stage.Inject(mix, cos, sin);
        }
        Mix(mix, taps, _mix, _mixNorm);
        for (int i = Math.Max(0, rows - History); i < rows; i++)
            mix.AsReadOnlySpan<float>().Slice(i * hidden, hidden).CopyTo(ContextRow(_length + i));
        _length += rows;
        _rollback = Math.Min(_rollback + rows, History - 1);
    }

    /// <summary>Discards speculative context after the target rejects a suffix.</summary>
    public void Truncate(int position)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (position != 0 && (position < _length - _rollback || position > _length))
            throw new ArgumentOutOfRangeException(nameof(position));
        _rollback = position == 0 ? 0 : _rollback - (_length - position);
        _length = position;
    }

    /// <summary>Generates a greedy block from the sampled anchor. Only verified target rows advance the state.</summary>
    public int[] Propose(int anchorToken, int maxDraft)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)anchorToken >= _target.VocabSize) throw new ArgumentOutOfRangeException(nameof(anchorToken));
        int rows = Math.Min(Math.Min(BlockSize, checked(maxDraft + 1)), _target.MaxContext - _length);
        if (rows <= 1 || _length == 0) return [];

        int hidden = _cfg.Hidden;
        using Tensor block = new(new TensorShape(rows, hidden), DType.F32);
        using Tensor anchor = _embedding.SliceRows(anchorToken, 1);
        using Tensor? wide = anchor.DType == DType.F32 ? null : ProjectionOps.EnsureF32(anchor);
        Span<float> data = block.AsSpan<float>();
        (wide ?? anchor).AsReadOnlySpan<float>().CopyTo(data);
        HostMath.RmsNormRows(data[..hidden], _embedNorm.AsReadOnlySpan<float>(), hidden, _cfg.Eps);
        _masks.AsReadOnlySpan<float>()[..(data.Length - hidden)].CopyTo(data[hidden..]);
        using Tensor cos = new(new TensorShape(rows, _cfg.Dim), DType.F32);
        using Tensor sin = new(cos.Shape, DType.F32);
        RopeTables.BuildRope(cos, sin, rows, _length, _cfg.Dim, _cfg.Dim, _cfg.Theta, RopeScaling.None);
        foreach (Stage stage in _stages) stage.Forward(block, cos, sin);
        HostMath.RmsNormRows(data, _norm.AsReadOnlySpan<float>(), hidden, _cfg.Eps);
        return Draw(block, rows - 1, anchorToken);
    }

    private Span<float> ContextRow(int position) => _context.AsSpan<float>().Slice(position % History * _cfg.Hidden, _cfg.Hidden);

    private void Mix(Tensor output, ReadOnlySpan<Tensor> taps, Tensor mix, Tensor norm)
    {
        Span<float> values = output.AsSpan<float>();
        values.Clear();
        for (int i = 0; i < taps.Length; i++)
        {
            float alpha = mix.AsReadOnlySpan<float>()[i];
            ReadOnlySpan<float> x = taps[i].AsReadOnlySpan<float>();
            for (int j = 0; j < values.Length; j++) values[j] += alpha * x[j];
        }
        HostMath.RmsNormRows(values, norm.AsReadOnlySpan<float>(), _cfg.Hidden, _cfg.Eps);
    }

    private int[] Draw(Tensor block, int count, int previous)
    {
        int hidden = _cfg.Hidden;
        int[] tokens = new int[count];
        using Tensor input = new(new TensorShape(1, 2 * (_rank + hidden)), DType.F32);
        using Tensor rnn = new(new TensorShape(1, 3 * _rank), DType.F32);
        using Tensor markov = new(new TensorShape(1, _rank), DType.F32);
        using Tensor predictions = block.SliceRows(1, count);
        using Tensor? logits = _folded ? Linear(_backend, predictions, _head) : null;
        Span<float> state = input.AsSpan<float>();
        state[.._rank].Clear();
        ContextRow(_length - 1).CopyTo(state[^hidden..]);
        for (int i = 0; i < count; i++)
        {
            ReadOnlySpan<float> row = predictions.AsReadOnlySpan<float>().Slice(i * hidden, hidden);
            _w1.AsReadOnlySpan<float>().Slice(previous * _rank, _rank).CopyTo(state[_rank..]);
            row.CopyTo(state[(2 * _rank)..]);
            // A fresh view exposes each host update to a backend that caches uploaded inputs by identity.
            using Tensor jointInput = input.Reshape(input.Shape);
            _backend.Linear(rnn, jointInput, _joint, _jointBias);
            ReadOnlySpan<float> gates = rnn.AsReadOnlySpan<float>();
            for (int j = 0; j < _rank; j++)
            {
                float candidate = MathF.Tanh(gates[_rank + j]);
                state[j] = candidate + (state[j] - candidate) / (1f + MathF.Exp(-gates[j]));
                markov.AsSpan<float>()[j] = MathF.Tanh(gates[2 * _rank + j]);
            }
            using Tensor headInput = markov.Reshape(markov.Shape);
            using Tensor delta = new(new TensorShape(1, _markov.Shape[0]), DType.F32);
            _backend.Linear(delta, headInput, _markov, _markovBias);
            ReadOnlySpan<float> baseline = logits is null ? row
                : logits.AsReadOnlySpan<float>().Slice(i * _target.PaddedVocabSize, _target.VocabSize);
            Span<float> combined = delta.AsSpan<float>();
            for (int j = 0; j < combined.Length; j++) combined[j] += baseline[j];
            // HF adds a hidden-space correction. GGUF folds the unembedding into markov_w2 at conversion.
            using Tensor combinedView = delta.Reshape(delta.Shape);
            using Tensor? projected = _folded ? null : Linear(_backend, combinedView, _head);
            Span<float> scores = (projected ?? delta).AsSpan<float>()[.._target.VocabSize];
            if (_target.LogitCap > 0)
                for (int j = 0; j < scores.Length; j++) scores[j] = _target.LogitCap * MathF.Tanh(scores[j] / _target.LogitCap);
            tokens[i] = previous = SamplerMath.ArgMax(scores);
        }
        return tokens;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Stage stage in _stages) stage.Dispose();
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _mapping?.Dispose();
        _host.Dispose();
    }
}
