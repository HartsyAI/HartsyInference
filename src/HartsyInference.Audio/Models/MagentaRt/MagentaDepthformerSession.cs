using HartsyInference.Core.Layers.Attention;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>The streaming state of one Magenta RT depthformer stream: the encoder, temporal and cross-attention windows, the
/// depth decoder's per-frame cache, the distance weighting of temporal self-attention, and the previous output frame.</summary>
public sealed class MagentaDepthformerSession : IDisposable
{
    private readonly MagentaDepthformerConfig _config;
    private bool _disposed;

    internal MagentaDepthformerSession(MagentaDepthformerConfig config)
    {
        _config = config;
        WindowSet windows = Windows(config);
        Encoder = windows.Encoder.Create();
        Temporal = windows.Temporal.Create();
        Cross = windows.Cross.Create();
        Depth = windows.Depth.Create();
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
    }

    private readonly record struct Window(MagentaStackSpec Stack, int Capacity)
    {
        internal RingKvCache Create() => new(Stack.Layers, Stack.Heads, Capacity, Stack.HeadDim);

        internal long Bytes => checked(2L * sizeof(float) * Stack.Layers * Stack.Heads * Capacity * Stack.HeadDim);
    }

    private readonly record struct WindowSet(Window Encoder, Window Temporal, Window Cross, Window Depth);

    private static WindowSet Windows(MagentaDepthformerConfig config) =>
        new(new(config.Encoder, checked(config.EncoderPast + 1)), new(config.Temporal, checked(config.TemporalPast + 1)),
            new(config.Temporal, checked(config.CrossPast + 1)), new(config.Depth, config.Codebooks));

    /// <summary>Ring tensors have shapes at open. Each layer allocates its full F32 key and value buffers on first append.</summary>
    internal static long WindowBytes(MagentaDepthformerConfig config)
    {
        WindowSet windows = Windows(config);
        return checked(windows.Encoder.Bytes + windows.Temporal.Bytes + windows.Cross.Bytes + windows.Depth.Bytes);
    }

    /// <summary>All backends build the distance weights in a full F32 table on the host at stream open.</summary>
    internal static long GateBytes(MagentaDepthformerConfig config) =>
        checked((long)config.Temporal.Heads * (config.TemporalPast + 1) * (config.TemporalPast + 1) * sizeof(float));

    private DistanceWeightedValues BuildWeighting(float alpha)
    {
        float rate = _config.DistanceDropRate;
        return new DistanceWeightedValues(_config.Temporal.Heads, _config.TemporalPast + 1,
            d => DistanceWeightedValues.KeepProbability(rate, alpha, d));
    }
}
