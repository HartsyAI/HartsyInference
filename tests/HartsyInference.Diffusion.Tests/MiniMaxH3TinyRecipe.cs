using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Tests.Duo;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Video.Pipelines;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The MiniMax-H3 recipe on tiny synthetic weights, registrable under a test family so a request goes through the
/// engine's video service as the CLI and the server send it: a three-layer F32 Qwen3-VL text tower over the full Qwen vocabulary
/// (width 5, the test DiT's text width), the two-block test DiT and the Duo fixture's tiny video VAE decoder. No encoders and no
/// audio VAE, so it takes text-to-video requests only.</summary>
internal sealed class MiniMaxH3TinyRecipe(string family) : IVideoRecipe
{
    /// <summary>Text tower layers: enough that a cancel can land between two of them.</summary>
    public const int TextLayers = 3;

    private const int TextHeadDim = 4, TextInner = 4, Vocab = 151_936;
    private readonly MiniMaxH3Recipe _metadata = new();

    public string Name => family;

    public VideoDefaults Defaults => _metadata.Defaults;

    public VideoConstraints Constraints => _metadata.Constraints;

    public VideoFeatures Supports => _metadata.Supports;

    public bool Matches(string familyId) => string.Equals(familyId, family, StringComparison.OrdinalIgnoreCase);

    public IVideoRecipePipeline Construct(RecipeContext context) => BuildPipeline(context.Backend);

    /// <summary>The tiny recipe pipeline on <paramref name="backend"/>; it owns every component it is built from.</summary>
    public static MiniMaxH3RecipePipeline BuildPipeline(IBackend backend) => BuildPipeline(backend, videoEncoder: null);

    /// <summary>As <see cref="BuildPipeline(IBackend)"/>, with a video VAE encoder (which a chain's carried tail needs; the
    /// caller keeps and disposes it) and the stage-timing, text-preload, latent-carry and mask-source seams set.</summary>
    public static MiniMaxH3RecipePipeline BuildPipeline(IBackend backend, MiniMaxH3VideoVaeEncoder? videoEncoder,
        bool? stageTiming = null, Action<string>? stageSink = null, bool legacyTextEncoderPreload = false,
        bool? chainCarryLatents = null, Action<Tensor>? videoSourceSink = null)
    {
        SafeTensorsLoader vaeWeights = new();
        vaeWeights.Load(Path.Combine("Fixtures/Duo", "duo_l3b_codec_stream.safetensors"));
        MiniMaxH3Transformer transformer = MiniMaxH3TinyPipeline.BuildTransformer();
        MiniMaxH3Pipeline pipeline = new(backend, transformer, MiniMaxH3TinyPipeline.BuildDecoder(vaeWeights, tileSize: 32),
            audioVae: null);
        TextTower text = BuildTextEncoder();
        return new MiniMaxH3RecipePipeline(backend, pipeline, transformer.Config, text.Encoder, new Qwen2Tokenizer(),
            [vaeWeights, text], videoVaeEncoder: videoEncoder)
        {
            StageTiming = stageTiming,
            StageSink = stageSink,
            LegacyTextEncoderPreload = legacyTextEncoderPreload,
            ChainCarryLatents = chainCarryLatents,
            VideoSourceSink = videoSourceSink,
        };
    }

    /// <summary>A loaded tiny text tower and the tensors it borrows; dispose the tower first, then this.</summary>
    /// <param name="withVision">Also loads a one-block Qwen3-VL vision tower (hidden 16, three deepstack mergers) whose weights
    /// are only enumerated, never run.</param>
    public static TextTower BuildTextEncoder(bool withVision = false)
    {
        Dictionary<string, Tensor> weights = new()
        {
            ["model.embed_tokens.weight"] = Make(new TensorShape(Vocab, MiniMaxH3DuoForwardTests.TextDim), 60),
        };
        int width = MiniMaxH3DuoForwardTests.TextDim;
        for (int i = 0; i < TextLayers; i++)
        {
            string p = $"model.layers.{i}";
            weights[$"{p}.input_layernorm.weight"] = Make(new TensorShape(width), 61 + i);
            weights[$"{p}.post_attention_layernorm.weight"] = Make(new TensorShape(width), 64 + i);
            weights[$"{p}.self_attn.q_norm.weight"] = Make(new TensorShape(TextHeadDim), 67 + i);
            weights[$"{p}.self_attn.k_norm.weight"] = Make(new TensorShape(TextHeadDim), 70 + i);
            weights[$"{p}.self_attn.q_proj.weight"] = Make(new TensorShape(TextHeadDim, width), 73 + i);
            weights[$"{p}.self_attn.k_proj.weight"] = Make(new TensorShape(TextHeadDim, width), 76 + i);
            weights[$"{p}.self_attn.v_proj.weight"] = Make(new TensorShape(TextHeadDim, width), 79 + i);
            weights[$"{p}.self_attn.o_proj.weight"] = Make(new TensorShape(width, TextHeadDim), 82 + i);
            weights[$"{p}.mlp.gate_proj.weight"] = Make(new TensorShape(TextInner, width), 85 + i);
            weights[$"{p}.mlp.up_proj.weight"] = Make(new TensorShape(TextInner, width), 88 + i);
            weights[$"{p}.mlp.down_proj.weight"] = Make(new TensorShape(width, TextInner), 91 + i);
        }
        if (withVision)
        {
            AddVisionTower(weights);
        }
        MiniMaxH3TextEncoder encoder = new(mropeSection: [1, 1, 0]);
        encoder.LoadWeights(weights);
        return new TextTower(encoder, weights);
    }

    private static void AddVisionTower(Dictionary<string, Tensor> weights)
    {
        const int hidden = 16, inner = 8, merged = hidden * 4;
        int width = MiniMaxH3DuoForwardTests.TextDim, seed = 200;
        void Add(string key, params long[] shape) => weights["visual." + key] = Make(new TensorShape(shape), seed++);
        Add("patch_embed.proj.weight", hidden, 3, 2, 16, 16);
        Add("patch_embed.proj.bias", hidden);
        Add("pos_embed.weight", 4, hidden);
        foreach (string norm in (string[])["norm1", "norm2"])
        {
            Add($"blocks.0.{norm}.weight", hidden);
            Add($"blocks.0.{norm}.bias", hidden);
        }
        Add("blocks.0.attn.qkv.weight", 3 * hidden, hidden);
        Add("blocks.0.attn.qkv.bias", 3 * hidden);
        Add("blocks.0.attn.proj.weight", hidden, hidden);
        Add("blocks.0.attn.proj.bias", hidden);
        Add("blocks.0.mlp.linear_fc1.weight", inner, hidden);
        Add("blocks.0.mlp.linear_fc1.bias", inner);
        Add("blocks.0.mlp.linear_fc2.weight", hidden, inner);
        Add("blocks.0.mlp.linear_fc2.bias", hidden);
        foreach ((string prefix, int normWidth) in (ValueTuple<string, int>[])[("merger", hidden),
            ("deepstack_merger_list.0", merged), ("deepstack_merger_list.1", merged), ("deepstack_merger_list.2", merged)])
        {
            Add($"{prefix}.norm.weight", normWidth);
            Add($"{prefix}.norm.bias", normWidth);
            Add($"{prefix}.linear_fc1.weight", merged, merged);
            Add($"{prefix}.linear_fc1.bias", merged);
            Add($"{prefix}.linear_fc2.weight", width, merged);
            Add($"{prefix}.linear_fc2.bias", width);
        }
    }

    private static Tensor Make(TensorShape shape, int seed) =>
        MiniMaxH3DuoForwardTests.MakeTensor(shape, MiniMaxH3DuoForwardTests.Values(seed, (int)shape.ElementCount, 0.5f));

    /// <summary>A tiny text tower and the weight tensors it reads.</summary>
    internal sealed class TextTower(MiniMaxH3TextEncoder encoder, Dictionary<string, Tensor> weights) : IDisposable
    {
        public MiniMaxH3TextEncoder Encoder { get; } = encoder;

        /// <summary>The checkpoint tensors the tower was loaded from, by key.</summary>
        public IReadOnlyDictionary<string, Tensor> Weights => weights;

        public void Dispose()
        {
            Encoder.Dispose();
            foreach (Tensor tensor in weights.Values)
            {
                tensor.Dispose();
            }
        }
    }
}
