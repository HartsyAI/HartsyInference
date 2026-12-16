namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>Geometry and variant switches of one macaron Conformer layer: half-step feed-forward, rotary self-attention, a gated depthwise
/// convolution module, a second half-step feed-forward and an optional closing LayerNorm. Every sublayer is pre-normed and residual.
/// Models fill it in; <see cref="ConformerLayer"/> reads nothing else.</summary>
public sealed record ConformerLayerConfig
{
    /// <summary>Layer width.</summary>
    public required int Dim { get; init; }

    /// <summary>Attention heads; keys and values use as many.</summary>
    public required int Heads { get; init; }

    /// <summary>Width of one attention head.</summary>
    public required int HeadDim { get; init; }

    /// <summary>Hidden width of each feed-forward.</summary>
    public required int Intermediate { get; init; }

    /// <summary>Depthwise kernel of the convolution module (odd; the module keeps the frame count).</summary>
    public required int ConvKernel { get; init; }

    /// <summary>Normalization of the pre-norms.</summary>
    public required ConformerNormKind Norm { get; init; }

    /// <summary>Feed-forward shape.</summary>
    public required ConformerFeedForwardKind FeedForward { get; init; }

    /// <summary>Activation of the feed-forwards (on the gate of a gated one).</summary>
    public required ConformerActivation FeedForwardActivation { get; init; }

    /// <summary>The normalization after the depthwise convolution.</summary>
    public required ConformerConvNormKind ConvNorm { get; init; }

    /// <summary>The activation after the depthwise convolution's normalization.</summary>
    public required ConformerActivation ConvActivation { get; init; }

    /// <summary>Whether the feed-forward projections carry biases.</summary>
    public bool FeedForwardBias { get; init; } = true;

    /// <summary>Whether the query, key and value projections carry biases.</summary>
    public bool AttentionInputBias { get; init; } = true;

    /// <summary>Whether the attention output projection carries a bias.</summary>
    public bool AttentionOutputBias { get; init; } = true;

    /// <summary>Whether the pointwise and depthwise convolutions of the convolution module carry biases.</summary>
    public bool ConvBias { get; init; }

    /// <summary>Whether queries and keys are RMS-normalized per head (before the rotary embedding).</summary>
    public bool QkNorm { get; init; }

    /// <summary>Whether a LayerNorm closes the layer.</summary>
    public bool FinalNorm { get; init; }

    /// <summary>Weight of each feed-forward's residual contribution.</summary>
    public float FeedForwardScale { get; init; } = 0.5f;

    /// <summary>Epsilon of the pre-norms, the closing norm and the convolution LayerNorm.</summary>
    public float NormEps { get; init; } = 1e-5f;

    /// <summary>Epsilon of the per-head query and key norms; required when <see cref="QkNorm"/> is on (upstream models use their <c>rms_norm_eps</c>).</summary>
    public float? QkNormEps { get; init; }

    /// <summary>Rotary base.</summary>
    public float RopeTheta { get; init; } = 10_000f;

    /// <summary>Whether attention may run its scores in F16 (the encoder-attention path measured safe for the model that asks).</summary>
    public bool AllowF16Attention { get; init; }

    /// <summary>Whether the config is internally consistent.</summary>
    public void Validate()
    {
        if (Dim <= 0 || Heads <= 0 || HeadDim <= 0 || Intermediate <= 0 || HeadDim % 2 != 0)
        {
            throw new ArgumentException("Conformer dimensions must be positive and the head width even.", nameof(ConformerLayerConfig));
        }
        if (Heads * HeadDim != Dim)
        {
            throw new ArgumentException($"Heads x HeadDim ({Heads} x {HeadDim}) must equal Dim ({Dim}).", nameof(ConformerLayerConfig));
        }
        if (QkNorm && QkNormEps is not > 0f)
        {
            throw new ArgumentException("QkNormEps must be set (and positive) when the queries and keys are normalized.", nameof(ConformerLayerConfig));
        }
        if (ConvKernel <= 0 || ConvKernel % 2 == 0)
        {
            throw new ArgumentException($"The convolution kernel ({ConvKernel}) must be odd.", nameof(ConformerLayerConfig));
        }
    }
}
