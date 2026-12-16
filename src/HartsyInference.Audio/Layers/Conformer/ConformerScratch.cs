using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>The buffers every <see cref="ConformerLayer"/> of a stack reuses, so a forward allocates them once instead of per layer, and the
/// rotary tables for the frame count.</summary>
public sealed class ConformerScratch : IDisposable
{
    private readonly Tensor[] _owned;
    private readonly int _dim;
    private Tensor? _keyMask;
    private Tensor? _convMask;
    private int _maskedFrames = -1;

    /// <summary>Allocates the buffers for <paramref name="tokens"/> frames; every tensor is F32.</summary>
    public ConformerScratch(ConformerLayerConfig config, int tokens)
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();
        ArgumentOutOfRangeException.ThrowIfLessThan(tokens, 1);
        int dim = config.Dim;
        _dim = dim;
        Tokens = tokens;
        TensorShape tokenMajor = new(tokens, dim);
        TensorShape channelMajor = new(1, dim, tokens);
        TensorShape splitHeads = new(1, tokens, config.Heads, config.HeadDim);
        TensorShape headMajor = new(1, config.Heads, tokens, config.HeadDim);
        TensorShape wide = new(tokens, config.Intermediate);

        CarrierA = new Tensor(tokenMajor, DType.F32);
        CarrierB = new Tensor(tokenMajor, DType.F32);
        Normed = new Tensor(tokenMajor, DType.F32);
        Projected = new Tensor(tokenMajor, DType.F32);
        Attention = new Tensor(tokenMajor, DType.F32);
        Hidden = new Tensor(wide, DType.F32);
        Activated = new Tensor(wide, DType.F32);
        Gate = new Tensor(wide, DType.F32);
        Query = new Tensor(splitHeads, DType.F32);
        Key = new Tensor(splitHeads, DType.F32);
        Value = new Tensor(splitHeads, DType.F32);
        QueryNormed = new Tensor(splitHeads, DType.F32);
        KeyNormed = new Tensor(splitHeads, DType.F32);
        QueryHeads = new Tensor(headMajor, DType.F32);
        KeyHeads = new Tensor(headMajor, DType.F32);
        ValueHeads = new Tensor(headMajor, DType.F32);
        AttentionHeads = new Tensor(headMajor, DType.F32);
        AttentionTokens = new Tensor(splitHeads, DType.F32);
        ConvChannels = new Tensor(channelMajor, DType.F32);
        ConvGate = new Tensor(new TensorShape(1, 2 * dim, tokens), DType.F32);
        ConvGateLeft = new Tensor(channelMajor, DType.F32);
        ConvGateRight = new Tensor(channelMajor, DType.F32);
        ConvGated = new Tensor(channelMajor, DType.F32);
        ConvDepthwise = new Tensor(channelMajor, DType.F32);
        ConvTokens = new Tensor(tokenMajor, DType.F32);
        RopeCos = new Tensor(new TensorShape(1, tokens, config.HeadDim), DType.F32);
        RopeSin = new Tensor(new TensorShape(1, tokens, config.HeadDim), DType.F32);
        ConformerRopeTables.Build(RopeCos, RopeSin, tokens, config.HeadDim, config.RopeTheta);
        // Held rather than built per call: Split takes a span, and a collection expression of a reference type allocates every time.
        GluHalves = [ConvGateLeft, ConvGateRight];
        _owned =
        [
            CarrierA, CarrierB, Normed, Projected, Attention, Hidden, Activated, Gate, Query, Key, Value, QueryNormed, KeyNormed, QueryHeads,
            KeyHeads, ValueHeads, AttentionHeads, AttentionTokens, ConvChannels, ConvGate, ConvGateLeft, ConvGateRight, ConvGated,
            ConvDepthwise, ConvTokens, RopeCos, RopeSin,
        ];
    }

    /// <summary>The frame count the buffers were allocated for; a forward must run over exactly that many frames.</summary>
    public int Tokens { get; }

    /// <summary>The additive attention mask <c>[tokens, tokens]</c> for a sequence whose frames from <paramref name="validFrames"/> on are padding:
    /// zero for a valid key column, a large negative number for a padded one. Rebuilt only when <paramref name="validFrames"/> changes.</summary>
    internal Tensor KeyMask(int validFrames)
    {
        BuildMasks(validFrames);
        return _keyMask!;
    }

    /// <summary>A <c>[1, dim, tokens]</c> multiplier that is one on valid frames and zero on padding, applied before the depthwise convolution.</summary>
    internal Tensor ConvMask(int validFrames)
    {
        BuildMasks(validFrames);
        return _convMask!;
    }

    private void BuildMasks(int validFrames)
    {
        if (_maskedFrames == validFrames)
        {
            return;
        }
        _keyMask?.Dispose();
        _convMask?.Dispose();
        _keyMask = new Tensor(new TensorShape(Tokens, Tokens), DType.F32);
        _convMask = new Tensor(new TensorShape(1, _dim, Tokens), DType.F32);
        Span<float> keys = _keyMask.AsSpan<float>();
        for (int row = 0; row < Tokens; row++)
        {
            keys.Slice(row * Tokens + validFrames, Tokens - validFrames).Fill(-1e30f);
        }
        Span<float> channels = _convMask.AsSpan<float>();
        for (int channel = 0; channel < _dim; channel++)
        {
            channels.Slice(channel * Tokens, validFrames).Fill(1f);
        }
        _maskedFrames = validFrames;
    }

    /// <summary>Residual carrier between sublayers.</summary>
    public Tensor CarrierA { get; }

    /// <summary>Second residual carrier.</summary>
    public Tensor CarrierB { get; }

    /// <summary>Normed sublayer input.</summary>
    public Tensor Normed { get; }

    /// <summary>Feed-forward down-projection output.</summary>
    public Tensor Projected { get; }

    /// <summary>Attention output projection.</summary>
    public Tensor Attention { get; }

    /// <summary>Feed-forward up projection.</summary>
    public Tensor Hidden { get; }

    /// <summary>Feed-forward activation.</summary>
    public Tensor Activated { get; }

    /// <summary>SwiGLU gate projection, then the gated product.</summary>
    public Tensor Gate { get; }

    /// <summary>Query projection, token-major per head.</summary>
    public Tensor Query { get; }

    /// <summary>Key projection.</summary>
    public Tensor Key { get; }

    /// <summary>Value projection.</summary>
    public Tensor Value { get; }

    /// <summary>Query after its per-head norm.</summary>
    public Tensor QueryNormed { get; }

    /// <summary>Key after its per-head norm.</summary>
    public Tensor KeyNormed { get; }

    /// <summary>Query, head-major.</summary>
    public Tensor QueryHeads { get; }

    /// <summary>Key, head-major.</summary>
    public Tensor KeyHeads { get; }

    /// <summary>Value, head-major.</summary>
    public Tensor ValueHeads { get; }

    /// <summary>Attention result, head-major.</summary>
    public Tensor AttentionHeads { get; }

    /// <summary>Attention result, token-major.</summary>
    public Tensor AttentionTokens { get; }

    /// <summary>Channel-major convolution input.</summary>
    public Tensor ConvChannels { get; }

    /// <summary>Pointwise expansion output.</summary>
    public Tensor ConvGate { get; }

    /// <summary>First half of the gated expansion.</summary>
    public Tensor ConvGateLeft { get; }

    /// <summary>Second half of the gated expansion.</summary>
    public Tensor ConvGateRight { get; }

    /// <summary>Gate activation, then the module's activation.</summary>
    public Tensor ConvGated { get; }

    /// <summary>The two halves, as one span argument.</summary>
    public Tensor[] GluHalves { get; }

    /// <summary>Depthwise convolution output.</summary>
    public Tensor ConvDepthwise { get; }

    /// <summary>Token-major convolution result.</summary>
    public Tensor ConvTokens { get; }

    /// <summary>Rotary cosine table <c>[1, tokens, headDim]</c>.</summary>
    public Tensor RopeCos { get; }

    /// <summary>Rotary sine table.</summary>
    public Tensor RopeSin { get; }

    /// <summary>Frees every buffer.</summary>
    public void Dispose()
    {
        foreach (Tensor tensor in _owned)
        {
            tensor.Dispose();
        }
        _keyMask?.Dispose();
        _convMask?.Dispose();
    }
}
