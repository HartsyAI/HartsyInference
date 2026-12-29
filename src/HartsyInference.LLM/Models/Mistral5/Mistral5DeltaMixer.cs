using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>CPU reference for one trained GDP mixer, including causal projection history and recurrent state.</summary>
public sealed class Mistral5DeltaMixer : IDisposable
{
    private readonly IBackend _backend;
    private readonly Mistral5Config _config;
    private readonly List<Tensor> _owned = [];
    private readonly Tensor _q, _k, _v, _gate, _decay, _beta, _output;
    private readonly Tensor _qTaps, _kTaps, _vTaps, _dtBias, _negativeExpA, _norm, _ones;
    private readonly Tensor _qHistory, _kHistory, _vHistory, _state;
    private readonly int _outputColumns;
    private bool _disposed;

    /// <summary>Loads only the selected GDP mixer from the checkpoint and initializes one sequence.</summary>
    public Mistral5DeltaMixer(IBackend backend, Mistral5Checkpoint checkpoint, int blockIndex)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(checkpoint);
        if (backend.Device != DeviceKind.Cpu)
            throw new NotSupportedException("The Mistral 5 GDP reference currently requires a CPU backend.");
        _backend = backend;
        _config = checkpoint.Config;
        ArgumentOutOfRangeException.ThrowIfNegative(blockIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockIndex, _config.Blocks.Count);
        Mistral5Block block = _config.Blocks[blockIndex];
        if (!block.UsesDeltaProduct)
            throw new ArgumentException("The selected block does not use gated DeltaProduct.", nameof(blockIndex));

        int model = _config.HiddenSize, heads = _config.DeltaValueHeads;
        int taps = _config.DeltaConvolutionSize, updates = _config.DeltaUpdates;
        int qColumns = checked(_config.DeltaQueryHeads * _config.DeltaQueryHeadSize);
        int kColumns = checked(qColumns * updates);
        _outputColumns = checked(heads * _config.DeltaValueHeadSize);
        int vColumns = checked(_outputColumns * updates);
        string prefix = string.Create(CultureInfo.InvariantCulture, $"layers.{block.MixerSlot}.attention.");
        try
        {
            _q = Load(checkpoint, prefix + "wq.weight", new TensorShape(qColumns, model));
            _k = Load(checkpoint, prefix + "wk.weight", new TensorShape(kColumns, model));
            _v = Load(checkpoint, prefix + "wv.weight", new TensorShape(vColumns, model));
            _gate = Load(checkpoint, prefix + "wo_gate.weight", new TensorShape(_outputColumns, model));
            _output = Load(checkpoint, prefix + "wo.weight", new TensorShape(model, _outputColumns));
            _decay = Load(checkpoint, prefix + "w_decay.weight", new TensorShape(heads, model));
            _beta = Load(checkpoint, prefix + "w_beta.weight", new TensorShape(heads * updates, model));
            _qTaps = Load(checkpoint, prefix + "q_conv1d.weight", new TensorShape(qColumns, taps));
            _kTaps = Load(checkpoint, prefix + "k_conv1d.weight", new TensorShape(kColumns, taps));
            _vTaps = Load(checkpoint, prefix + "v_conv1d.weight", new TensorShape(vColumns, taps));
            _norm = Load(checkpoint, prefix + "o_norm.weight", new TensorShape(_outputColumns));
            _dtBias = Load(checkpoint, prefix + "decay.dt_bias", new TensorShape(heads));
            _negativeExpA = Load(checkpoint, prefix + "decay.A_log", new TensorShape(heads));
            _ones = Own(new(new TensorShape(heads), DType.F32));
            _ones.AsSpan<float>().Fill(1f);
            Span<float> negativeExp = _negativeExpA.AsSpan<float>();
            for (int i = 0; i < heads; i++)
                negativeExp[i] = -MathF.Exp(negativeExp[i]);
            _qHistory = Own(new(new TensorShape(taps - 1, qColumns), DType.F32));
            _kHistory = Own(new(new TensorShape(taps - 1, kColumns), DType.F32));
            _vHistory = Own(new(new TensorShape(taps - 1, vColumns), DType.F32));
            _state = Own(new(new TensorShape(heads, _config.DeltaValueHeadSize, _config.DeltaQueryHeadSize), DType.F32));
            // Materialize the zeroed cache storage before the caller releases the loading reservation.
            _ = _qHistory.AsRef();
            _ = _kHistory.AsRef();
            _ = _vHistory.AsRef();
            _ = _state.AsRef();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Clears the histories and recurrent state before the start of a new sequence.</summary>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _qHistory.AsSpan<float>().Clear();
        _kHistory.AsSpan<float>().Clear();
        _vHistory.AsSpan<float>().Clear();
        _state.AsSpan<float>().Clear();
    }

    /// <summary>Projects normalized input [tokens, hidden] and appends to the carried sequence.</summary>
    public void Forward(Tensor output, Tensor input)
        => Forward(output, input, null);

    /// <summary>Byte count of one F32 snapshot of the recurrent state and all three histories.</summary>
    internal long SnapshotBytes => checked((_state.ElementCount + _qHistory.ElementCount
        + _kHistory.ElementCount + _vHistory.ElementCount) * sizeof(float));

    /// <summary>Reserves and captures the base state before a provisional block runs.</summary>
    internal Rollback Capture(int slots) => new(this, slots);

    /// <summary>Appends one batch and records prefix states when a rollback buffer is supplied.</summary>
    internal void Forward(Tensor output, Tensor input, Rollback? rollback)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (input.Shape.Rank != 2 || input.Shape[1] != _config.HiddenSize || output.Shape != input.Shape
            || input.Device != _backend.Device || output.Device != _backend.Device || input.DType != DType.F32
            || output.DType != DType.F32 || input.Shape[0] <= 0)
        {
            throw new ArgumentException("A Mistral 5 GDP mixer takes matching F32 CPU [tokens, hidden] tensors.");
        }

        int tokens = checked((int)input.Shape[0]), heads = _config.DeltaValueHeads, updates = _config.DeltaUpdates;
        int valueSize = _config.DeltaValueHeadSize, keySize = _config.DeltaQueryHeadSize;
        using Tensor q = Convolve(input, _q, _qTaps, _qHistory, tokens, rollback?.QueryHistory);
        using Tensor k = Convolve(input, _k, _kTaps, _kHistory, tokens, rollback?.KeyHistory);
        using Tensor v = Convolve(input, _v, _vTaps, _vHistory, tokens, rollback?.ValueHistory);
        using Tensor qView = q.Reshape(new TensorShape(tokens, _config.DeltaQueryHeads, keySize));
        using Tensor kView = k.Reshape(new TensorShape(tokens, _config.DeltaQueryHeads, updates, keySize));
        using Tensor vView = v.Reshape(new TensorShape(tokens, heads, updates, valueSize));
        using Tensor decay = new(new TensorShape(tokens, heads), DType.F32);
        using Tensor beta = new(new TensorShape(tokens, heads * updates), DType.F32);
        using Tensor intermediate = new(new TensorShape(tokens, heads, valueSize), DType.F32);
        Project(decay, input, _decay);
        Project(beta, input, _beta);
        _backend.AffineBroadcastLastDim(decay, decay, _ones, _dtBias);
        _backend.Softplus(decay, decay);
        _backend.AffineBroadcastLastDim(decay, decay, _negativeExpA, null);
        if (_config.DeltaDecayFloor is float floor)
            _backend.Clamp(decay, decay, floor, 0f);
        _backend.Sigmoid(beta, beta);
        using Tensor betaView = beta.Reshape(new TensorShape(tokens, heads, updates));
        Span<float> prefixStates = rollback is null ? [] : rollback.PrefixStates;
        GatedDeltaProductReference.Apply(intermediate, _state, qView, kView, vView, decay, betaView, prefixStates);

        using Tensor outputFlat = intermediate.Reshape(new TensorShape(tokens, _outputColumns));
        using Tensor gate = new(outputFlat.Shape, DType.F32);
        Project(gate, input, _gate);
        _backend.Silu(gate, gate);
        _backend.Mul(outputFlat, outputFlat, gate);
        using Tensor groups = intermediate.Reshape(new TensorShape(tokens * heads, valueSize));
        using Tensor norm = _norm.Reshape(new TensorShape(heads, valueSize));
        for (int t = 0; t < tokens; t++)
        {
            for (int h = 0; h < heads; h++)
            {
                using Tensor row = groups.SliceRows(t * heads + h, 1);
                using Tensor gamma = norm.SliceRows(h, 1);
                using Tensor gammaVector = gamma.Reshape(new TensorShape(valueSize));
                _backend.RmsNorm(row, row, gammaVector, _config.NormEpsilon);
            }
        }
        Project(output, outputFlat, _output);
    }

    private Tensor Convolve(Tensor input, Tensor weight, Tensor taps, Tensor history, int tokens,
        Tensor? historySnapshots)
    {
        int historyRows = _config.DeltaConvolutionSize - 1, columns = checked((int)weight.Shape[0]);
        using Tensor combined = new(new TensorShape(historyRows + tokens, columns), DType.F32);
        if (historyRows > 0)
        {
            using Tensor prefix = combined.SliceRows(0, historyRows);
            _backend.CopyTo(prefix, history);
        }
        using Tensor projected = combined.SliceRows(historyRows, tokens);
        Project(projected, input, weight);
        using Tensor convolved = new(combined.Shape, DType.F32);
        _backend.DepthwiseConvFrames(convolved, combined, taps, historyRows + tokens, 1, columns,
            _config.DeltaConvolutionSize, historyRows);
        if (historyRows > 0)
        {
            if (historySnapshots is not null)
            {
                for (int prefix = 1; prefix < tokens; prefix++)
                {
                    using Tensor source = combined.SliceRows(prefix, historyRows);
                    using Tensor destination = historySnapshots.SliceRows(prefix * historyRows, historyRows);
                    _backend.CopyTo(destination, source);
                }
            }
            using Tensor tail = combined.SliceRows(tokens, historyRows);
            _backend.CopyTo(history, tail);
        }
        using Tensor current = convolved.SliceRows(historyRows, tokens);
        _backend.Silu(current, current);
        return current.To(DeviceKind.Cpu);
    }

    private Tensor Load(Mistral5Checkpoint checkpoint, string key, TensorShape shape)
    {
        Tensor mapped = checkpoint.GetTensor(key);
        if (mapped.Shape != shape || (mapped.DType != DType.BF16 && mapped.DType != DType.F32))
        {
            mapped.Dispose();
            throw new InvalidDataException($"Mistral 5 weight '{key}' must be BF16 or F32 {shape}, got {mapped.DType} {mapped.Shape}.");
        }
        if (checkpoint.MapsProjection(key, shape, mapped.DType))
            return Own(mapped);

        using (mapped)
            return Own(mapped.CastTo(DType.F32));
    }

    private void Project(Tensor output, Tensor input, Tensor weight)
    {
        if (weight.DType == DType.BF16)
            ProjectionOps.ProjectHostHead(_backend, output, input, weight, Mistral5Checkpoint.ProjectionWindowRows);
        else
            _backend.Linear(output, input, weight, null);
    }

    private Tensor Own(Tensor tensor)
    {
        _owned.Add(tensor);
        return tensor;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Tensor tensor in _owned)
            tensor.Dispose();
    }

    /// <summary>Owns base and intermediate prefix copies for one mixer and one provisional block.</summary>
    internal sealed class Rollback : IDisposable
    {
        private readonly Mistral5DeltaMixer _mixer;
        private readonly Tensor _states;
        private readonly List<Tensor> _owned = [];

        internal Rollback(Mistral5DeltaMixer mixer, int slots)
        {
            _mixer = mixer;
            try
            {
                _states = new(new TensorShape(slots, mixer._state.ElementCount), DType.F32);
                _owned.Add(_states);
                mixer._state.AsReadOnlySpan<float>().CopyTo(_states.AsSpan<float>());
                QueryHistory = CaptureHistory(mixer._qHistory, slots);
                KeyHistory = CaptureHistory(mixer._kHistory, slots);
                ValueHistory = CaptureHistory(mixer._vHistory, slots);
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        internal Tensor? QueryHistory { get; }
        internal Tensor? KeyHistory { get; }
        internal Tensor? ValueHistory { get; }
        internal Span<float> PrefixStates => _states.AsSpan<float>()[(int)_mixer._state.ElementCount..];

        /// <summary>Restores recurrence and raw convolution frames for the accepted prefix.</summary>
        internal void Restore(int accepted)
        {
            using Tensor row = _states.SliceRows(accepted, 1);
            row.AsReadOnlySpan<float>().CopyTo(_mixer._state.AsSpan<float>());
            RestoreHistory(_mixer._qHistory, QueryHistory, accepted);
            RestoreHistory(_mixer._kHistory, KeyHistory, accepted);
            RestoreHistory(_mixer._vHistory, ValueHistory, accepted);
        }

        private Tensor? CaptureHistory(Tensor history, int slots)
        {
            long rows = history.Shape[0];
            if (rows == 0)
                return null;
            Tensor snapshots = new(new TensorShape(slots * rows, history.Shape[1]), DType.F32);
            _owned.Add(snapshots);
            using Tensor first = snapshots.SliceRows(0, rows);
            _mixer._backend.CopyTo(first, history);
            return snapshots;
        }

        private void RestoreHistory(Tensor history, Tensor? snapshots, int accepted)
        {
            if (snapshots is null)
                return;
            long rows = history.Shape[0];
            using Tensor source = snapshots.SliceRows(accepted * rows, rows);
            _mixer._backend.CopyTo(history, source);
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            foreach (Tensor value in _owned)
                value.Dispose();
        }
    }
}
