using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>One CPU reference decoder block with its wide residual, mixer state, and optional FFN.</summary>
public sealed class Mistral5DecoderBlock : IDisposable
{
    private readonly IBackend _backend;
    private readonly Mistral5Config _config;
    private readonly List<IDisposable> _owned = [];
    private readonly Mistral5DeltaMixer? _delta;
    private readonly Mistral5SparseMixer? _sparse;
    private readonly Mistral5WideResidual _attention;
    private readonly Mistral5WideResidual? _feedForward, _shortcut;
    private readonly Mistral5Projection? _up, _down;
    private readonly Mistral5ShortcutMoe? _moe;
    private readonly Tensor _attentionNorm;
    private readonly Tensor? _feedForwardNorm, _shortcutNorm;
    private bool _disposed;

    /// <summary>Loads the block and prepares bounded CPU mixer state for one sequence.</summary>
    public Mistral5DecoderBlock(IBackend backend, Mistral5Checkpoint checkpoint, int blockIndex, int capacity)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(checkpoint);
        _config = checkpoint.Config;
        ArgumentOutOfRangeException.ThrowIfNegative(blockIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockIndex, _config.Blocks.Count);
        Mistral5Block block = _config.Blocks[blockIndex];

        _backend = backend;
        string attention = string.Create(CultureInfo.InvariantCulture, $"layers.{block.MixerSlot}.");
        try
        {
            if (block.UsesDeltaProduct)
                _delta = Own(new Mistral5DeltaMixer(backend, checkpoint, blockIndex));
            else
                _sparse = Own(new Mistral5SparseMixer(backend, checkpoint, blockIndex, capacity));
            _attention = Mistral5WideResidual.Load(checkpoint, attention + "attention_connection");
            _attentionNorm = LoadNorm(checkpoint, attention + "attention_norm.weight");
            if (block.FeedForwardWeightSlot is int feedForwardSlot)
            {
                string ff = string.Create(CultureInfo.InvariantCulture, $"layers.{feedForwardSlot}.");
                _feedForward = Mistral5WideResidual.Load(checkpoint, ff + "ffn_connection");
                _feedForwardNorm = LoadNorm(checkpoint, ff + "ffn_norm.weight");
                if (block.UsesExperts)
                {
                    _shortcut = Mistral5WideResidual.LoadReadout(checkpoint, ff + "shortcut_moe_reader.read_logit");
                    _shortcutNorm = LoadNorm(checkpoint, ff + "shortcut_moe_pre_norm.weight");
                    _moe = Own(new Mistral5ShortcutMoe(backend, checkpoint, blockIndex));
                }
                else
                {
                    int dim = _config.HiddenSize, wide = _config.DenseIntermediateSize;
                    _up = Own(Mistral5Projection.Load(checkpoint, ff + "ffn.ffn.w1", wide, dim));
                    _down = Own(Mistral5Projection.Load(checkpoint, ff + "ffn.ffn.w2", dim, wide));
                }
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Resets the mixer before a new sequence.</summary>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_delta is not null) _delta.Reset();
        else _sparse!.Reset();
    }

    /// <summary>Applies the decoder block to [streams, tokens, hidden] in place.</summary>
    public void Forward(Tensor streams)
        => Forward(streams, null, null);

    /// <summary>Byte count of one recurrent snapshot. Sparse layers only track an append cursor.</summary>
    internal long SnapshotBytes => _delta?.SnapshotBytes ?? 0;

    /// <summary>Captures the base of a provisional chunk for a recurrent mixer.</summary>
    internal Mistral5DeltaMixer.Rollback? Capture(int slots) => _delta?.Capture(slots);

    /// <summary>Restores the recurrent prefix or rewinds the sparse cache visibility.</summary>
    internal void Restore(Mistral5DeltaMixer.Rollback? rollback, int accepted, int length)
    {
        if (rollback is not null)
            rollback.Restore(accepted);
        else
            _sparse!.Rewind(length);
    }

    /// <summary>Runs the full block over a batch while retaining GDP prefix states when requested.</summary>
    internal void Forward(Tensor streams, Mistral5ExpertWindow? expertWindow, Mistral5DeltaMixer.Rollback? rollback)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (streams.Shape.Rank != 3 || streams.Shape[0] != _config.ResidualStreams || streams.Shape[1] <= 0
            || streams.Shape[2] != _config.HiddenSize || streams.DType != DType.F32 || streams.Device != _backend.Device)
        {
            throw new ArgumentException("A Mistral 5 decoder block takes F32 [streams, tokens, hidden] tensors.");
        }
        TensorShape shape = new(streams.Shape[1], _config.HiddenSize);
        using Tensor input = new(shape, DType.F32);
        using Tensor output = new(shape, DType.F32);
        using Tensor scratch = new(shape, DType.F32);
        using Tensor? shortcut = _shortcut is null ? null : new(shape, DType.F32);

        if (_shortcut is not null && shortcut is not null)
        {
            _shortcut.Read(_backend, shortcut, streams, scratch);
            _backend.RmsNorm(shortcut, shortcut, _shortcutNorm!, _config.NormEpsilon);
        }
        _attention.Read(_backend, input, streams, scratch);
        _backend.RmsNorm(input, input, _attentionNorm, _config.NormEpsilon);
        if (_delta is not null) _delta.Forward(output, input, rollback);
        else _sparse!.Forward(output, input);
        _attention.Write(_backend, streams, output, scratch);
        if (_feedForward is null) return;

        _feedForward.Read(_backend, input, streams, scratch);
        _backend.RmsNorm(input, input, _feedForwardNorm!, _config.NormEpsilon);
        if (_moe is not null)
        {
            _moe.Forward(output, shortcut!, input, expertWindow);
        }
        else
        {
            using Tensor hidden = new(new TensorShape(streams.Shape[1], _config.DenseIntermediateSize), DType.F32);
            _up!.Forward(_backend, hidden, input);
            Mistral5Expert.Activate(_backend, hidden, _config.FeedForwardClamp);
            _down!.Forward(_backend, output, hidden);
        }
        _feedForward.Write(_backend, streams, output, scratch);
    }

    private Tensor LoadNorm(Mistral5Checkpoint checkpoint, string key)
    {
        using Tensor weight = checkpoint.GetTensor(key);
        if (weight.Shape != new TensorShape(_config.HiddenSize) || (weight.DType != DType.BF16 && weight.DType != DType.F32))
            throw new InvalidDataException($"Invalid Mistral 5 RMS norm '{key}' shape or dtype.");
        return Own(weight.CastTo(DType.F32));
    }

    private T Own<T>(T value) where T : IDisposable
    {
        _owned.Add(value);
        return value;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (IDisposable value in _owned)
            value.Dispose();
    }
}
