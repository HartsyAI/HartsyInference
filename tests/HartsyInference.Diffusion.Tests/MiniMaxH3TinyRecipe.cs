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
/// <param name="chainReady">Also builds a tiny video VAE encoder and a runnable vision tower, so the engine can run a chain with a
/// start or end image; stage timing is on and its lines go to <see cref="StageLines"/>.</param>
internal sealed class MiniMaxH3TinyRecipe(string family, bool chainReady = false) : IVideoRecipe
{
    /// <summary>Stage lines of every pipeline this recipe built with <c>chainReady</c>.</summary>
    public List<string> StageLines { get; } = [];

    /// <summary>The pipeline this recipe built last.</summary>
    public MiniMaxH3RecipePipeline? Last { get; private set; }

    /// <summary>Text tower layers: enough that a cancel can land between two of them.</summary>
    public const int TextLayers = 3;

    /// <summary>The text tower's head width, which its rope tables carry per token.</summary>
    internal const int TextHeadDim = 4;

    private const int TextInner = 4, Vocab = 151_936;
    private readonly MiniMaxH3Recipe _metadata = new();

    public string Name => family;

    public VideoDefaults Defaults => _metadata.Defaults;

    public VideoConstraints Constraints => _metadata.Constraints;

    public VideoFeatures Supports => _metadata.Supports;

    public bool Matches(string familyId) => string.Equals(familyId, family, StringComparison.OrdinalIgnoreCase);

    public IVideoRecipePipeline Construct(RecipeContext context)
    {
        if (!chainReady)
        {
            return Last = BuildPipeline(context.Backend);
        }
        MiniMaxH3TinyVideoEncoder encoder = new();
        return Last = BuildPipeline(context.Backend, encoder.Encoder, stageTiming: true,
            line =>
            {
                lock (StageLines)
                {
                    StageLines.Add(line);
                }
            }, withVision: true, owned: encoder);
    }

    /// <summary>The tiny recipe pipeline on <paramref name="backend"/>; it owns every component it is built from.</summary>
    public static MiniMaxH3RecipePipeline BuildPipeline(IBackend backend) => BuildPipeline(backend, videoEncoder: null);

    /// <summary>As <see cref="BuildPipeline(IBackend)"/>, with a video VAE encoder (which a chain's carried tail needs; the
    /// caller keeps and disposes it unless it hands it over as <paramref name="owned"/>) and the stage-timing, text-preload,
    /// latent-carry and mask-source seams set. <paramref name="withVision"/> loads a runnable vision tower, which a start or
    /// end image needs.</summary>
    public static MiniMaxH3RecipePipeline BuildPipeline(IBackend backend, MiniMaxH3VideoVaeEncoder? videoEncoder,
        bool? stageTiming = null, Action<string>? stageSink = null, bool legacyTextEncoderPreload = false,
        bool? chainCarryLatents = null, Action<Tensor>? videoSourceSink = null, bool withVision = false,
        IDisposable? owned = null, bool chainPromptLookahead = true)
    {
        SafeTensorsLoader vaeWeights = new();
        vaeWeights.Load(Path.Combine("Fixtures/Duo", "duo_l3b_codec_stream.safetensors"));
        MiniMaxH3Transformer transformer = MiniMaxH3TinyPipeline.BuildTransformer();
        MiniMaxH3Pipeline pipeline = new(backend, transformer, MiniMaxH3TinyPipeline.BuildDecoder(vaeWeights, tileSize: 32),
            audioVae: null);
        TextTower text = BuildTextEncoder(withVision);
        List<IDisposable> loaders = [vaeWeights, text];
        if (owned is not null)
        {
            loaders.Add(owned);
        }
        return new MiniMaxH3RecipePipeline(backend, pipeline, transformer.Config, text.Encoder, new Qwen2Tokenizer(),
            loaders, videoVaeEncoder: videoEncoder)
        {
            StageTiming = stageTiming,
            StageSink = stageSink,
            LegacyTextEncoderPreload = legacyTextEncoderPreload,
            ChainCarryLatents = chainCarryLatents,
            VideoSourceSink = videoSourceSink,
            ChainPromptLookahead = chainPromptLookahead,
        };
    }

    /// <summary>A loaded tiny text tower and the tensors it borrows; dispose the tower first, then this.</summary>
    /// <param name="withVision">Also loads a 25-block Qwen3-VL vision tower (hidden 32, three deepstack mergers) that runs on a
    /// start or end image.</param>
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
        // Hidden 32 over the preset's 16 heads gives a head width of 2, which the split-half rope needs; 25 blocks reach the
        // preset's last deepstack tap (block 24), so the tower runs end to end.
        const int hidden = 32, inner = 8, merged = hidden * 4, depth = 25;
        int width = MiniMaxH3DuoForwardTests.TextDim, seed = 200;
        void Add(string key, params long[] shape) => weights["visual." + key] = Make(new TensorShape(shape), seed++);
        Add("patch_embed.proj.weight", hidden, 3, 2, 16, 16);
        Add("patch_embed.proj.bias", hidden);
        Add("pos_embed.weight", 4, hidden);
        for (int b = 0; b < depth; b++)
        {
            foreach (string norm in (string[])["norm1", "norm2"])
            {
                Add($"blocks.{b}.{norm}.weight", hidden);
                Add($"blocks.{b}.{norm}.bias", hidden);
            }
            Add($"blocks.{b}.attn.qkv.weight", 3 * hidden, hidden);
            Add($"blocks.{b}.attn.qkv.bias", 3 * hidden);
            Add($"blocks.{b}.attn.proj.weight", hidden, hidden);
            Add($"blocks.{b}.attn.proj.bias", hidden);
            Add($"blocks.{b}.mlp.linear_fc1.weight", inner, hidden);
            Add($"blocks.{b}.mlp.linear_fc1.bias", inner);
            Add($"blocks.{b}.mlp.linear_fc2.weight", hidden, inner);
            Add($"blocks.{b}.mlp.linear_fc2.bias", hidden);
        }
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
