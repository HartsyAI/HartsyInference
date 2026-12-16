using HartsyInference.Audio.Layers.Conformer;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Mert2;

/// <summary>MERT-v2's Conformer layer: the shared <see cref="ConformerLayer"/> with LayerNorm pre-norms, exact-GELU feed-forwards, no query
/// or key norms, a bias-free convolution module with an inner LayerNorm, and a closing LayerNorm. This class only maps the checkpoint's
/// <c>encoder.layers.N</c> keys onto the shared layer's tensors.
///
/// <para>Attention runs with <c>allowF16</c>: this is 7500-token encoder attention, where F16 scores are safe against the released weights.</para></summary>
internal sealed class Mert2ConformerLayer
{
    private readonly Mert2Config _config;
    private ConformerLayer? _layer;

    /// <summary>Builds the layer; call <see cref="LoadWeights"/> before <see cref="Forward"/>.</summary>
    public Mert2ConformerLayer(Mert2Config config) => _config = config;

    /// <summary>Scratch for <paramref name="tokens"/> frames, shared by every layer of the stack.</summary>
    public static ConformerScratch CreateScratch(Mert2Config config, int tokens) => new(ToConformerConfig(config), tokens);

    /// <summary>Loads the layer from <c>encoder.layers.N</c>; converted tensors are appended to <paramref name="owned"/> for the encoder to free.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix, List<Tensor> owned)
    {
        int dim = _config.Dim;
        int inner = _config.Intermediate;
        Tensor Load(string key, params long[] shape) => Mert2Ops.Load(weights, $"{prefix}.{key}", owned, shape);
        ConformerFeedForwardWeights FeedForward(string norm, string name) => new()
        {
            NormWeight = Load($"{norm}.weight", dim),
            NormBias = Load($"{norm}.bias", dim),
            Up = Load($"{name}.w_1.weight", inner, dim),
            UpBias = Load($"{name}.w_1.bias", inner),
            Down = Load($"{name}.w_2.weight", dim, inner),
            DownBias = Load($"{name}.w_2.bias", dim),
        };
        ConformerLayerWeights layerWeights = new()
        {
            FeedForward1 = FeedForward("ffn1_layer_norm", "ffn1"),
            AttentionNormWeight = Load("attn_layer_norm.weight", dim),
            AttentionNormBias = Load("attn_layer_norm.bias", dim),
            Query = Load("attn.query_proj.weight", dim, dim),
            QueryBias = Load("attn.query_proj.bias", dim),
            Key = Load("attn.key_proj.weight", dim, dim),
            KeyBias = Load("attn.key_proj.bias", dim),
            Value = Load("attn.value_proj.weight", dim, dim),
            ValueBias = Load("attn.value_proj.bias", dim),
            Output = Load("attn.out_proj.weight", dim, dim),
            OutputBias = Load("attn.out_proj.bias", dim),
            ConvNormWeight = Load("conv_module.layer_norm.weight", dim),
            ConvNormBias = Load("conv_module.layer_norm.bias", dim),
            ConvPointwise1 = Load("conv_module.conv_block.1.weight", 2 * dim, dim, 1),
            ConvDepthwise = Load("conv_module.conv_block.3.weight", dim, 1, _config.ConformerConvKernel),
            ConvInnerNormWeight = Load("conv_module.conv_block.4.1.weight", dim),
            ConvInnerNormBias = Load("conv_module.conv_block.4.1.bias", dim),
            ConvPointwise2 = Load("conv_module.conv_block.6.weight", dim, dim, 1),
            FeedForward2 = FeedForward("ffn2_layer_norm", "ffn2"),
            FinalNormWeight = Load("final_layer_norm.weight", dim),
            FinalNormBias = Load("final_layer_norm.bias", dim),
        };
        _layer = new ConformerLayer(ToConformerConfig(_config), layerWeights);
    }

    /// <summary>Runs the layer from <paramref name="input"/> into <paramref name="output"/>; the two must be different buffers.</summary>
    public void Forward(IBackend backend, Tensor input, Tensor output, ConformerScratch scratch)
        => (_layer ?? throw new InvalidOperationException("Call LoadWeights before Forward.")).Forward(backend, input, output, scratch);

    /// <summary>Every tensor the backend should preload before a forward.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _layer?.EnumerateWeights() ?? [];

    private static ConformerLayerConfig ToConformerConfig(Mert2Config config) => new()
    {
        Dim = config.Dim,
        Heads = config.Heads,
        HeadDim = config.HeadDim,
        Intermediate = config.Intermediate,
        ConvKernel = config.ConformerConvKernel,
        Norm = ConformerNormKind.LayerNorm,
        FeedForward = ConformerFeedForwardKind.Plain,
        FeedForwardActivation = ConformerActivation.GeluErf,
        ConvNorm = ConformerConvNormKind.LayerNorm,
        ConvActivation = ConformerActivation.GeluErf,
        FinalNorm = true,
        NormEps = config.LayerNormEps,
        RopeTheta = config.RopeTheta,
        AllowF16Attention = true,
    };
}
