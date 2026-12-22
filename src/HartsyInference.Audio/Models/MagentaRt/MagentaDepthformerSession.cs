using HartsyInference.Audio.Layers;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>The streaming state of one Magenta RT depthformer stream: the encoder, temporal and cross-attention windows, the
/// depth decoder's per-frame cache, the distance weighting of temporal self-attention, and the previous output frame.</summary>
public sealed class MagentaDepthformerSession : IDisposable
{
    private readonly MagentaDepthformerConfig _config;
    private readonly (Tensor Cos, Tensor Sin)?[] _depthRotary;
    private bool _disposed;

    internal MagentaDepthformerSession(MagentaDepthformerConfig config)
    {
        _config = config;
        _depthRotary = new (Tensor, Tensor)?[config.Codebooks];
        Encoder = new RingKvCache(config.Encoder.Layers, config.Encoder.Heads, config.EncoderPast + 1, config.Encoder.HeadDim);
        Temporal = new RingKvCache(config.Temporal.Layers, config.Temporal.Heads, config.TemporalPast + 1, config.Temporal.HeadDim);
        Cross = new RingKvCache(config.Temporal.Layers, config.Temporal.Heads, config.CrossPast + 1, config.Temporal.HeadDim);
        Depth = new RingKvCache(config.Depth.Layers, config.Depth.Heads, config.Codebooks, config.Depth.HeadDim);
        Weighting = BuildWeighting(config.DistanceDropAlpha);
        PreviousFrame = Enumerable.Repeat(config.StartId, config.Codebooks).ToArray();
    }

    /// <summary>Frames stepped so far.</summary>
    public long Frames => Temporal.Steps;

    /// <summary>The last output frame (absolute ids), the start frame before the first step; the next step's temporal input.</summary>
    public int[] PreviousFrame { get; internal set; }

    internal RingKvCache Encoder { get; }

    internal RingKvCache Temporal { get; }

    internal RingKvCache Cross { get; }

    internal RingKvCache Depth { get; }

    internal DistanceWeightedValues Weighting { get; private set; }

    internal (Tensor Cos, Tensor Sin) DepthRotary(int position)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _depthRotary[position] ??= SinglePrecisionRope.At(_config.Depth.HeadDim, position, _config.RopeWavelength);
    }

    /// <summary>Sets the per-frame decay of the temporal self-attention's distance weighting (upstream's runtime
    /// <c>dropout_alpha</c>); lower values fade the decoder's own past faster.</summary>
    public void SetDistanceAlpha(float alpha)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!(alpha > 0f && alpha < 1f)) throw new ArgumentOutOfRangeException(nameof(alpha), alpha, "The decay lies in (0, 1).");
        DistanceWeightedValues previous = Weighting;
        Weighting = BuildWeighting(alpha);
        previous.Dispose();
    }

    /// <summary>Frees every window.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Encoder.Dispose();
        Temporal.Dispose();
        Cross.Dispose();
        Depth.Dispose();
        Weighting.Dispose();
        foreach ((Tensor Cos, Tensor Sin)? table in _depthRotary)
        {
            if (table is not { } pair) continue;
            pair.Cos.Dispose();
            pair.Sin.Dispose();
        }
    }

    private DistanceWeightedValues BuildWeighting(float alpha)
    {
        float rate = _config.DistanceDropRate;
        return new DistanceWeightedValues(_config.Temporal.Heads, _config.TemporalPast + 1,
            d => DistanceWeightedValues.KeepProbability(rate, alpha, d));
    }
}
