namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>The tensor names and shapes of a Magenta RT depthformer checkpoint (<c>params/depthformer/…</c> of upstream's
/// safetensors file, the flattened Flax parameter tree). Dense kernels are stored <c>[in, out]</c>; attention input
/// projections <c>[in, heads, headDim]</c>; the attention output projection <c>[out, heads, headDim]</c>.</summary>
public static class MagentaDepthformerCheckpoint
{
    /// <summary>The prefix of every depthformer tensor.</summary>
    public const string Prefix = "params/depthformer/";

    /// <summary>The encoder embedding: style (MusicCoCa) table and projection, regular-channel table.</summary>
    internal const string StyleTable = Prefix + "encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding";
    internal const string StyleProjection = Prefix + "encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel";
    internal const string RegularTable = Prefix + "encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding";
    internal const string EncoderNorm = Prefix + "encoder/body/encoder_ln/";
    internal const string DecoderTable = Prefix + "decoder/decoder_embedding/embedding/embedding";
    internal const string DepthBody = Prefix + "decoder/depth_body/";

    internal static string EncoderLayer(int layer) => $"{Prefix}encoder/body/transformer/x_layers_{layer}/";

    internal static string TemporalLayer(int layer) => $"{Prefix}decoder/temporal_body/transformer/x_layers_{layer}/";

    internal static string DepthLayer(int layer) => $"{DepthBody}transformer/x_layers_{layer}/";

    /// <summary>Every depthformer tensor the engine reads for <paramref name="config"/>, with its stored shape.</summary>
    public static IReadOnlyDictionary<string, long[]> ExpectedShapes(MagentaDepthformerConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        Dictionary<string, long[]> shapes = new(StringComparer.Ordinal)
        {
            [StyleTable] = [config.StyleTableLevels * config.StyleVocab, config.StyleEmbedding],
            [StyleProjection] = [config.StyleEmbedding, config.Encoder.Width],
            [RegularTable] = [config.RegularRows, config.Encoder.Width],
            [EncoderNorm + "scale"] = [config.Encoder.Width],
            [EncoderNorm + "bias"] = [config.Encoder.Width],
            [DecoderTable] = [config.OutputVocab, config.Temporal.Width],
            [DepthBody + "depth_input_adapter/kernel"] = [config.Temporal.Width, config.Depth.Width],
            [DepthBody + "final_ln/scale"] = [config.Depth.Width],
            [DepthBody + "final_ln/bias"] = [config.Depth.Width],
            [DepthBody + "to_logits/kernel"] = [config.Depth.Width, config.OutputVocab],
            [DepthBody + "to_logits/bias"] = [config.OutputVocab],
        };
        for (int i = 0; i < config.Encoder.Layers; i++)
        {
            AddAttention(shapes, EncoderLayer(i) + "self_attention/", config.Encoder, sinks: true);
            AddFeedForward(shapes, EncoderLayer(i) + "ffn/", config.Encoder);
        }
        for (int i = 0; i < config.Temporal.Layers; i++)
        {
            AddAttention(shapes, TemporalLayer(i) + "self_attention/", config.Temporal, sinks: true);
            AddAttention(shapes, TemporalLayer(i) + "cross_attention/", config.Temporal, sinks: true);
            AddFeedForward(shapes, TemporalLayer(i) + "ffn/", config.Temporal);
        }
        for (int i = 0; i < config.Depth.Layers; i++)
        {
            AddAttention(shapes, DepthLayer(i) + "self_attention/", config.Depth, sinks: false);
            AddFeedForward(shapes, DepthLayer(i) + "ffn/", config.Depth);
        }
        return shapes;
    }

    private static void AddAttention(Dictionary<string, long[]> shapes, string prefix, MagentaStackSpec spec, bool sinks)
    {
        long[] projection = [spec.Width, spec.Heads, spec.HeadDim];
        shapes[prefix + "attention/query_projection/kernel"] = projection;
        shapes[prefix + "attention/key_projection/kernel"] = projection;
        shapes[prefix + "attention/value_projection/kernel"] = projection;
        shapes[prefix + "output_projection/kernel"] = projection;
        shapes[prefix + "pre_norm/scale"] = [spec.Width];
        shapes[prefix + "post_norm/scale"] = [spec.Width];
        if (sinks) shapes[prefix + "attention/sink_scalars"] = [spec.Heads];
    }

    private static void AddFeedForward(Dictionary<string, long[]> shapes, string prefix, MagentaStackSpec spec)
    {
        shapes[prefix + "ffn_layer1/kernel"] = [spec.Width, spec.Hidden];
        shapes[prefix + "ffn_layer1/bias"] = [spec.Hidden];
        shapes[prefix + "ffn_layer2/kernel"] = [spec.Hidden, spec.Width];
        shapes[prefix + "ffn_layer2/bias"] = [spec.Width];
        shapes[prefix + "pre_norm/scale"] = [spec.Width];
        shapes[prefix + "post_norm/scale"] = [spec.Width];
    }
}
