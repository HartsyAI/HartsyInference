using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Models.Vae.QwenImage;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Executes the layered branch of <see cref="QwenImagePipeline.GenerateFromTokens"/> and the RGBA VAE encode at tiny size, on the CPU backend.
/// The DiT is the parity fixture's tiny Layered transformer and the text encoder is a tiny random Llama-style stack; the VAE is the REAL
/// Qwen-Image-Layered VAE, because its encoder and decoder have fixed widths, so the tests run only when <c>HARTSY_QWEN_LAYERED_VAE</c> names that
/// file (a skipped run is not evidence). They check that the branch runs, shapes and finiteness, determinism, and that the condition's alpha
/// reaches the latent; numeric parity of the DiT is <see cref="QwenImageLayeredDitParityTests"/>, and the VAE has no reference run here.</summary>
public sealed class QwenImageLayeredPipelineTests
{
    private const int Side = 64;
    private const int Layers = 2;

    public sealed class LayeredVaeFactAttribute : FactAttribute
    {
        public LayeredVaeFactAttribute()
        {
            string? path = Environment.GetEnvironmentVariable("HARTSY_QWEN_LAYERED_VAE");
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                Skip = "SKIPPED: HARTSY_QWEN_LAYERED_VAE does not name the Qwen-Image-Layered VAE file; the layered pipeline branch did not run.";
        }
    }

    private static string FixtureDir => Path.Combine(AppContext.BaseDirectory, "Fixtures", "QwenImageLayered");

    private static Dictionary<string, Tensor> VaeWeights(SafeTensorsLoader loader)
    {
        loader.Load(Environment.GetEnvironmentVariable("HARTSY_QWEN_LAYERED_VAE")!);
        return loader.GetAllTensors().ToDictionary(kv => kv.Key, kv => TensorCasts.EnsureF32(kv.Value));
    }

    private static Tensor Random(Random rng, float scale, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        foreach (ref float v in t.AsSpan<float>())
            v = (float)(rng.NextDouble() * 2 - 1) * scale;
        return t;
    }

    private static Tensor Ones(int n)
    {
        Tensor t = new(new TensorShape(n), DType.F32);
        t.AsSpan<float>().Fill(1f);
        return t;
    }

    private static LlamaStyleEncoder TinyEncoder()
    {
        LlamaStyleEncoderConfig config = LlamaStyleEncoderConfig.Qwen2_5_VL_7B with
        {
            HiddenSize = 48, NumLayers = 1, NumQueryHeads = 2, NumKvHeads = 1, HeadDim = 24, IntermediateSize = 64, VocabSize = 300,
        };
        Random rng = new(11);
        Dictionary<string, Tensor> w = new()
        {
            ["model.embed_tokens.weight"] = Random(rng, 0.5f, 300, 48),
            ["model.norm.weight"] = Ones(48),
            ["model.layers.0.input_layernorm.weight"] = Ones(48),
            ["model.layers.0.post_attention_layernorm.weight"] = Ones(48),
            ["model.layers.0.self_attn.q_proj.weight"] = Random(rng, 0.1f, 48, 48),
            ["model.layers.0.self_attn.k_proj.weight"] = Random(rng, 0.1f, 24, 48),
            ["model.layers.0.self_attn.v_proj.weight"] = Random(rng, 0.1f, 24, 48),
            ["model.layers.0.self_attn.o_proj.weight"] = Random(rng, 0.1f, 48, 48),
            ["model.layers.0.self_attn.q_norm.weight"] = Ones(24),
            ["model.layers.0.self_attn.k_norm.weight"] = Ones(24),
            ["model.layers.0.mlp.gate_proj.weight"] = Random(rng, 0.1f, 64, 48),
            ["model.layers.0.mlp.up_proj.weight"] = Random(rng, 0.1f, 64, 48),
            ["model.layers.0.mlp.down_proj.weight"] = Random(rng, 0.1f, 48, 64),
        };
        LlamaStyleEncoder encoder = new(config);
        encoder.LoadWeights(w);
        return encoder;
    }

    /// <summary>The tiny Layered DiT. Its weights borrow <paramref name="loader"/>'s mapping, so the caller keeps the loader alive as long as the transformer.</summary>
    private static QwenImageTransformer TinyDit(out QwenImageConfig config, out SafeTensorsLoader loader)
    {
        config = QwenImageConfig.Layered with { HiddenSize = 128, NumHeads = 1, Depth = 2, ContextDim = 48 };
        loader = new SafeTensorsLoader();
        loader.Load(Path.Combine(FixtureDir, "dit.safetensors"));
        Dictionary<string, Tensor> raw = new();
        foreach (string key in loader.Descriptors.Keys)
            raw[key] = loader.GetTensor(key);
        QwenImageTransformer transformer = new(config);
        transformer.LoadWeights(QwenImageCheckpointConverter.Convert(raw).Transformer);
        return transformer;
    }

    /// <summary>An RGBA condition <c>[1, 4, Side, Side]</c> in [-1, 1]: a gradient with a half-transparent lower half.</summary>
    private static Tensor Condition(float alphaBottom)
    {
        Tensor t = new(new TensorShape(1, 4, Side, Side), DType.F32);
        Span<float> v = t.AsSpan<float>();
        int plane = Side * Side;
        for (int y = 0; y < Side; y++)
            for (int x = 0; x < Side; x++)
            {
                int i = y * Side + x;
                v[i] = x / (Side - 1f) * 2 - 1;
                v[plane + i] = y / (Side - 1f) * 2 - 1;
                v[2 * plane + i] = 0.25f;
                v[3 * plane + i] = y < Side / 2 ? 1f : alphaBottom;
            }
        return t;
    }

    [LayeredVaeFact]
    public void RgbaEncode_AtTinySize_ProducesAFiniteLatent_ThatDependsOnAlpha()
    {
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = new();
        QwenImageVaeEncoder encoder = new(VaeConfig.QwenImage);
        encoder.LoadWeights(VaeWeights(loader));
        Assert.Equal(4, encoder.InChannels);

        using Tensor opaque = Condition(1f);
        using Tensor translucent = Condition(-1f);
        using Tensor a = encoder.Encode(cpu, opaque);
        using Tensor b = encoder.Encode(cpu, translucent);

        Assert.Equal(new TensorShape(1, 16, Side / 8, Side / 8), a.Shape);
        ReadOnlySpan<float> av = a.AsSpan<float>(), bv = b.AsSpan<float>();
        double difference = 0;
        for (int i = 0; i < av.Length; i++)
        {
            Assert.True(float.IsFinite(av[i]) && float.IsFinite(bv[i]));
            difference += Math.Abs(av[i] - bv[i]);
        }
        Assert.True(difference > 1e-3, $"the alpha channel did not reach the latent (sum |difference| {difference:E3})");
        Assert.Throws<ArgumentException>(() => encoder.Encode(cpu, new Tensor(new TensorShape(1, 3, Side, Side), DType.F32)));
    }

    [LayeredVaeFact]
    public void LayeredBranch_RunsAtTinySize_AndIsDeterministic()
    {
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = new();
        Dictionary<string, Tensor> vaeWeights = VaeWeights(loader);
        QwenImageVaeDecoder decoder = new(VaeConfig.QwenImage);
        decoder.LoadWeights(vaeWeights);
        QwenImageVaeEncoder encoder = new(VaeConfig.QwenImage);
        encoder.LoadWeights(vaeWeights);
        using QwenImageTransformer transformer = TinyDit(out QwenImageConfig config, out SafeTensorsLoader ditLoader);
        using SafeTensorsLoader keepDitWeights = ditLoader;
        using LlamaStyleEncoder textEncoder = TinyEncoder();
        using QwenImagePipeline pipeline = new(cpu, textEncoder, transformer, decoder, encoder, config);
        using Tensor condition = Condition(0f);

        byte[][] Run(bool cfgNormalize)
        {
            QwenImageLayeredOptions options = new(Layers);
            TextToImageRequest request = new() { Prompt = "x", NegativePrompt = " ", Width = Side, Height = Side, Steps = 2, CfgScale = 4f, Seed = 5 };
            pipeline.GenerateFromTokens([5, 6, 7, 8, 9, 10], [5, 6, 7, 8], request, promptDropIndex: 2, negativeDropIndex: 2,
                editRefImages: [condition], layered: options, cfgNormalize: cfgNormalize);
            return [.. options.Result];
        }

        byte[][] first = Run(cfgNormalize: true);
        byte[][] again = Run(cfgNormalize: true);
        byte[][] unnormalized = Run(cfgNormalize: false);

        Assert.Equal(Layers, first.Length);
        foreach (byte[] layer in first)
            Assert.Equal(Side * Side * 4, layer.Length);
        for (int i = 0; i < Layers; i++)
            Assert.Equal(first[i], again[i]);
        // Two layers decoded from different latent frames differ, and cfg_normalize changes the guided prediction.
        Assert.False(first[0].AsSpan().SequenceEqual(first[1]));
        Assert.False(first[0].AsSpan().SequenceEqual(unnormalized[0]) && first[1].AsSpan().SequenceEqual(unnormalized[1]));
    }

    [LayeredVaeFact]
    public void LayeredBranch_RefusesAConditionOfTheWrongSize()
    {
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = new();
        Dictionary<string, Tensor> vaeWeights = VaeWeights(loader);
        QwenImageVaeDecoder decoder = new(VaeConfig.QwenImage);
        decoder.LoadWeights(vaeWeights);
        QwenImageVaeEncoder encoder = new(VaeConfig.QwenImage);
        encoder.LoadWeights(vaeWeights);
        using QwenImageTransformer transformer = TinyDit(out QwenImageConfig config, out SafeTensorsLoader ditLoader);
        using SafeTensorsLoader keepDitWeights = ditLoader;
        using LlamaStyleEncoder textEncoder = TinyEncoder();
        using QwenImagePipeline pipeline = new(cpu, textEncoder, transformer, decoder, encoder, config);
        using Tensor condition = Condition(1f);
        TextToImageRequest request = new() { Prompt = "x", Width = Side * 2, Height = Side, Steps = 1, CfgScale = 4f, Seed = 1 };

        Assert.Throws<ArgumentException>(() => pipeline.GenerateFromTokens([5, 6], [5, 6], request,
            editRefImages: [condition], layered: new QwenImageLayeredOptions(Layers)));
    }
}
