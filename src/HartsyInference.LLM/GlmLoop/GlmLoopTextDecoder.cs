using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.DeepSeekV41;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Dsa;

namespace HartsyInference.LLM.GlmLoop;

/// <summary>GLM-5.4 text-only CPU reference for one sequence. Each instance owns its mappings and caches.
/// Use one caller at a time. This low-level decoder takes token IDs and returns logits, without a chat template,
/// tokenizer, sampling, vision or speculative decoding.</summary>
public sealed class GlmLoopTextDecoder : IDisposable
{
    private readonly IBackend _backend;
    private readonly GlmLoopTextConfig _config;
    private readonly int _capacity;
    private readonly List<IDisposable> _owned = [];
    private readonly GlmLoopLayer[] _layers;
    private DsaAttentionState[]? _states;
    private readonly Tensor[] _gateWeights, _gateBiases;
    private readonly Tensor _embedding, _unitGain, _norm, _head;
    private bool _disposed;

    /// <summary>Number of tokens committed to all visits.</summary>
    public int Length => _states?[0].Length ?? 0;

    /// <summary>Open a local GLM-5.4 Hugging Face directory on CPU, with storage for up to
    /// <paramref name="capacity"/> tokens. Text weights may be floating point or row-major MXFP8.
    /// Start with a short context. Every visit has its own cache and the model file set is large.</summary>
    public static GlmLoopTextDecoder Open(string directory, int capacity, CancellationToken cancel = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        cancel.ThrowIfCancellationRequested();
        using FileStream stream = File.OpenRead(Path.Combine(directory, "config.json"));
        using JsonDocument json = JsonDocument.Parse(stream);
        GlmLoopTextConfig config = new(json.RootElement);
        if (capacity < 1 || capacity > config.MaxPositions) throw new ArgumentOutOfRangeException(nameof(capacity));
        GlmLoopCheckpoint source = new(directory);
        CpuBackend cpu = new();
        try
        {
            GlmLoopTextDecoder model = new(cpu, config, source, capacity, cancel);
            model.Own(source);
            model.Own(cpu);
            return model;
        }
        catch
        {
            cpu.Dispose();
            source.Dispose();
            throw;
        }
    }

    internal GlmLoopTextDecoder(IBackend backend, GlmLoopTextConfig config, IModelWeightSource source, int capacity,
        CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(source);
        if (capacity < 1 || capacity > config.MaxPositions) throw new ArgumentOutOfRangeException(nameof(capacity));
        _backend = backend;
        _config = config;
        _capacity = capacity;
        LoopLayerPlan plan = config.Schedule.Plan;
        DsaAttentionSettings attention = config.Attention;
        _layers = new GlmLoopLayer[plan.PhysicalLayers];
        _gateWeights = new Tensor[plan.Count];
        _gateBiases = new Tensor[plan.Count];
        int hidden = attention.Dim;
        cancel.ThrowIfCancellationRequested();
        IRopeRowSource rope = DeepSeekV41RopeTable.Build(attention.QkRopeDim, capacity, config.Theta, scaling: null);
        try
        {
            _embedding = Own(source.Read("model.language_model.embed_tokens.weight"));
            _head = Own(source.Read("lm_head.weight"));
            _norm = Own(WeightReads.ReadF32(source, "model.language_model.norm.weight"));
            if (_embedding.Shape != new TensorShape(config.Vocabulary, hidden) || _head.Shape != _embedding.Shape
                || _norm.Shape != new TensorShape(hidden))
                throw new InvalidDataException("GLM loop embedding, head or final normalization does not match the text config.");
            _unitGain = Own(new Tensor(new TensorShape(hidden), DType.F32));
            _unitGain.AsSpan<float>().Fill(1);
            for (int i = 0; i < plan.Count; i++)
            {
                cancel.ThrowIfCancellationRequested();
                _gateWeights[i] = Own(WeightReads.ReadF32(source, $"loop_region_gate_1_{i}.weight"));
                _gateBiases[i] = Own(WeightReads.ReadF32(source, $"loop_region_gate_1_{i}.bias"));
                if (_gateWeights[i].Shape != new TensorShape(1, hidden) || _gateBiases[i].Shape != new TensorShape(1))
                    throw new InvalidDataException($"Invalid shape for GLM loop gate {i}.");
            }
            for (int i = 0; i < _layers.Length; i++)
            {
                cancel.ThrowIfCancellationRequested();
                _layers[i] = Own(new GlmLoopLayer(backend, config, i, source, rope, cancel));
            }
            cancel.ThrowIfCancellationRequested();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Append the next tokens and return owned [tokens, vocabulary] F32 logits. A failed append can be retried.</summary>
    public Tensor Forward(ReadOnlySpan<int> ids, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancel.ThrowIfCancellationRequested();
        if (ids.IsEmpty || ids.Length > _capacity - Length)
            throw new ArgumentException("Supply a nonempty GLM loop chunk that fits the remaining context.", nameof(ids));
        return Append(ids, _states ??= CreateStates(_capacity), project: true, cancel);
    }

    internal DsaAttentionState[] CreateStates(int capacity)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (capacity < 1 || capacity > _capacity) throw new ArgumentOutOfRangeException(nameof(capacity));
        LoopLayerPlan plan = _config.Schedule.Plan;
        DsaAttentionState[] states = new DsaAttentionState[plan.Slots];
        try
        {
            for (int i = 0; i < states.Length; i++)
            {
                int owner = _config.Schedule.Anchor(i);
                int keyWidth = i == plan.FirstSlot(owner) ? _config.Attention.Indexer!.HeadDim : 0;
                states[i] = new DsaAttentionState(capacity, _config.Attention, keyWidth);
            }
            return states;
        }
        catch
        {
            foreach (DsaAttentionState? state in states) state?.Dispose();
            throw;
        }
    }

    internal Tensor Append(ReadOnlySpan<int> ids, DsaAttentionState[] states, bool project, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancel.ThrowIfCancellationRequested();
        int start = states[0].Length;
        int hidden = _config.Attention.Dim;
        using Tensor stream = new(new TensorShape(ids.Length, hidden), DType.F32);
        if (!_backend.TryGatherRowsResident(stream, _embedding, ids))
        {
            using Tensor index = IndexTensor.Rows(ids);
            RowIndexReference.Gather(stream, _embedding, index);
        }

        LoopLayerPlan plan = _config.Schedule.Plan;
        DsaKeySelection?[] selections = new DsaKeySelection?[plan.PhysicalLayers];
        using Tensor cycleInput = new(stream.Shape, DType.F32);
        using Tensor norm = new(stream.Shape, DType.F32);
        Tensor result = new(new TensorShape(ids.Length, project ? _config.Vocabulary : hidden), DType.F32);
        try
        {
            int cycle = 0;
            for (int slot = 0; slot < plan.Slots; slot++)
            {
                cancel.ThrowIfCancellationRequested();
                if (plan.StartsVisit(slot)) _backend.CopyTo(cycleInput, stream);
                int layer = plan.Order[slot];
                _layers[layer].Forward(stream, slot, start, states, selections, cancel);
                if (layer == plan.End - 1)
                {
                    GlmLoopDamping.Apply(_backend, stream, cycleInput, stream, _unitGain, _gateWeights[cycle], _gateBiases[cycle]);
                    cycle++;
                }
            }
            cancel.ThrowIfCancellationRequested();
            _backend.RmsNorm(norm, stream, _norm, _config.Attention.NormEps);
            if (project) Project(result, norm, cancel);
            else _backend.CopyTo(result, norm);
            cancel.ThrowIfCancellationRequested();
            return result;
        }
        catch
        {
            // Appending only overwrites slots at or beyond Length. Restore all write cursors together.
            foreach (DsaAttentionState state in states) state.Length = start;
            result.Dispose();
            throw;
        }
    }

    internal void Project(Tensor logits, Tensor hidden, CancellationToken cancel) =>
        ProjectionOps.ProjectHostHead(_backend, logits, hidden, _head, windowRows: 4096, cancel);

    /// <summary>Reuse the allocated caches for a new sequence.</summary>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_states is not null)
            foreach (DsaAttentionState state in _states) state.Reset();
    }

    private T Own<T>(T value) where T : IDisposable
    {
        _owned.Add(value);
        return value;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_states is not null)
            foreach (DsaAttentionState state in _states) state.Dispose();
        foreach (IDisposable item in _owned) item.Dispose();
        _owned.Clear();
    }
}
