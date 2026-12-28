using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>A CPU reference block combining gated DeltaProduct and the dense FFN over the wide residual streams.</summary>
public sealed class Mistral5DenseDeltaBlock : IDisposable
{
    private readonly IBackend _backend;
    private readonly Mistral5Config _config;
    private readonly List<IDisposable> _owned = [];
    private readonly Mistral5DeltaMixer _mixer;
    private readonly Mistral5WideResidual _attention, _feedForward;
    private readonly Mistral5Projection _up, _down;
    private readonly Tensor _attentionNorm, _feedForwardNorm;
    private bool _disposed;

    /// <summary>Loads one decoder block that contains a GDP mixer followed by a dense FFN.</summary>
    public Mistral5DenseDeltaBlock(IBackend backend, Mistral5Checkpoint checkpoint, int blockIndex)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(checkpoint);
        _config = checkpoint.Config;
        ArgumentOutOfRangeException.ThrowIfNegative(blockIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockIndex, _config.Blocks.Count);
        Mistral5Block block = _config.Blocks[blockIndex];
        if (!block.UsesDeltaProduct || block.UsesExperts || block.FeedForwardWeightSlot is not int denseSlot)
            throw new ArgumentException("The selected block does not contain a GDP mixer followed by a dense FFN.", nameof(blockIndex));

        _backend = backend;
        string attention = string.Create(CultureInfo.InvariantCulture, $"layers.{block.MixerSlot}.");
        string feedForward = string.Create(CultureInfo.InvariantCulture, $"layers.{denseSlot}.");
        try
        {
            _mixer = Own(new Mistral5DeltaMixer(backend, checkpoint, blockIndex));
            _attention = Mistral5WideResidual.Load(checkpoint, attention + "attention_connection");
            _feedForward = Mistral5WideResidual.Load(checkpoint, feedForward + "ffn_connection");
            _attentionNorm = LoadNorm(checkpoint, attention + "attention_norm.weight");
            _feedForwardNorm = LoadNorm(checkpoint, feedForward + "ffn_norm.weight");
            _up = Own(Mistral5Projection.Load(checkpoint, feedForward + "ffn.ffn.w1", _config.DenseIntermediateSize, _config.HiddenSize));
            _down = Own(Mistral5Projection.Load(checkpoint, feedForward + "ffn.ffn.w2", _config.HiddenSize, _config.DenseIntermediateSize));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Resets the mixer before a new sequence.</summary>
    public void Reset() => _mixer.Reset();

    /// <summary>Applies both residual updates to [streams, tokens, hidden] in place.</summary>
    public void Forward(Tensor streams)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (streams.Shape.Rank != 3 || streams.Shape[0] != _config.ResidualStreams || streams.Shape[1] <= 0
            || streams.Shape[2] != _config.HiddenSize || streams.DType != DType.F32 || streams.Device != _backend.Device)
        {
            throw new ArgumentException("A Mistral 5 GDP block takes F32 [streams, tokens, hidden] tensors.");
        }
        TensorShape shape = new(streams.Shape[1], _config.HiddenSize);
        using Tensor input = new(shape, DType.F32);
        using Tensor output = new(shape, DType.F32);
        using Tensor scratch = new(shape, DType.F32);
        using Tensor hidden = new(new TensorShape(streams.Shape[1], _config.DenseIntermediateSize), DType.F32);

        _attention.Read(_backend, input, streams, scratch);
        _backend.RmsNorm(input, input, _attentionNorm, _config.NormEpsilon);
        _mixer.Forward(output, input);
        _attention.Write(_backend, streams, output, scratch);
        _feedForward.Read(_backend, input, streams, scratch);
        _backend.RmsNorm(input, input, _feedForwardNorm, _config.NormEpsilon);
        _up.Forward(_backend, hidden, input);
        Mistral5Expert.Activate(_backend, hidden, _config.FeedForwardClamp);
        _down.Forward(_backend, output, hidden);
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
