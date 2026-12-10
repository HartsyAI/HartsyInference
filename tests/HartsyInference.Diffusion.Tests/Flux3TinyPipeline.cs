using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A <see cref="Flux3Pipeline"/> over random tiny weights: a transformer of two per-mode and three joint blocks, a two-layer text encoder
/// and <see cref="IrisZTestData"/>'s VAE. Random weights say nothing about image quality; runs are compared with each other.</summary>
internal sealed class Flux3TinyPipeline : IDisposable
{
    /// <summary>Two taps of the 32-wide tiny encoder.</summary>
    public const int Context = 64;

    /// <summary>The transformer's per-mode and joint blocks, the denoising steps and the image's side.</summary>
    public const int Depth = 2, Joint = 3, Steps = 2, Side = 32;

    private const int Hidden = 128, Mlp = 384, EncoderHidden = 32, EncoderLayers = 2, Vocabulary = 64;

    private readonly IDisposable _knobs = KnobProfile.Create("flux3-tiny").With(EngineKnobs.DitF16, false).With(EngineKnobs.KeepModels, true).Push();
    private readonly Random _rng = new(5);
    private readonly LlamaStyleEncoder _encoder;
    private readonly Tensor _bnMean = IrisZTestData.Filled(0f, IrisZTestData.Channels);
    private readonly Tensor _bnVar = IrisZTestData.Filled(1f, IrisZTestData.Channels);

    /// <param name="flowMap">True for the step-distilled build.</param>
    /// <param name="device">Runs everything on this backend, which the caller owns; null runs on the CPU.</param>
    public Flux3TinyPipeline(bool flowMap, IBackend? device = null)
    {
        Dictionary<string, Tensor> weights = TransformerWeights(flowMap);
        Flux3Config config = Flux3Config.FromWeights(weights) with
        {
            InChannels = IrisZTestData.Channels, VaeLatentChannels = IrisZTestData.LatentChannels, ContextInDim = Context, TextEncoderLayers = [1, 2],
        };
        Transformer = new Flux3Transformer(config);
        Transformer.LoadWeights(weights);
        _encoder = new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_VL_4B with
        {
            HiddenSize = EncoderHidden, NumLayers = EncoderLayers, NumQueryHeads = 2, NumKvHeads = 1, HeadDim = 16, IntermediateSize = 64, VocabSize = Vocabulary,
        });
        _encoder.LoadWeights(EncoderWeights());
        IrisZTestData.VaeWeights vaeWeights = new();
        VaeDecoder decoder = new(IrisZTestData.Vae);
        decoder.LoadWeights(vaeWeights);
        VaeEncoder encoder = new(IrisZTestData.Vae);
        encoder.LoadWeights(vaeWeights);
        Pipeline = new Flux3Pipeline(device ?? Cpu, _encoder, Transformer, decoder, encoder, _bnMean, _bnVar);
    }

    public CpuBackend Cpu { get; } = new();

    public Flux3Transformer Transformer { get; }

    public Flux3Pipeline Pipeline { get; }

    /// <param name="blankReference">Sends a mid-grey reference, near the zeros a lost one becomes.</param>
    public byte[] Generate(bool reference, Action<GenerationProgress>? onStep = null, bool blankReference = false)
    {
        using Tensor image = IrisZTestData.Random(new Random(3), 1, 3, Side, Side);
        if (blankReference)
            image.AsSpan<float>().Clear();
        TextToImageRequest request = new() { Prompt = "", Width = Side, Height = Side, Steps = Steps, CfgScale = 3.5f, Seed = 1 };
        return Pipeline.Generate(Prompt(7, 8, 9), Prompt(4), request, reference ? [image] : null, onStep).rgbData;
    }

    private static Flux3PromptTokens Prompt(params int[] ids)
    {
        float[] ones = new float[ids.Length];
        Array.Fill(ones, 1f);
        return new Flux3PromptTokens(new WeightedTokenSequence(ids, ones) { UniformWeight = 1f }.PadToMultiple(8, 0), ids.Length);
    }

    private Dictionary<string, Tensor> TransformerWeights(bool flowMap)
    {
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
        {
            ["emb_in.image.weight"] = Random(Hidden, IrisZTestData.Channels),
            ["emb_in.image_cond.weight"] = Random(Hidden, IrisZTestData.Channels),
            ["txt_in.weight"] = Random(Hidden, Context),
            ["time_in.in_layer.weight"] = Random(Hidden, 256),
            ["time_in.out_layer.weight"] = Random(Hidden, Hidden),
            ["final_layer.image.adaLN_modulation.1.weight"] = Random(2 * Hidden, Hidden),
            ["final_layer.image.linear.weight"] = Random(IrisZTestData.Channels, Hidden),
        };
        if (flowMap)
        {
            w["ref_time_in.in_layer.weight"] = Random(Hidden, 256);
            w["ref_time_in.out_layer.weight"] = Random(Hidden, Hidden);
        }
        foreach (string mode in new[] { "image", "image_cond", "txt" })
        {
            w[$"early_stream_modulations.{mode}.lin.weight"] = Random(3 * Hidden, Hidden);
            w[$"single_stream_modulations.{mode}.lin.weight"] = Random(3 * Hidden, Hidden);
        }
        foreach ((string stack, int count) in new[] { ("content_mode_blocks.image", Depth), ("content_mode_blocks.image_cond", Depth), ("txt_mode_blocks", Depth), ("single_blocks", Joint) })
        {
            for (int i = 0; i < count; i++)
            {
                foreach (string projection in new[] { "q_proj", "k_proj", "v_proj", "attn_out" })
                    w[$"{stack}.{i}.{projection}.weight"] = Random(Hidden, Hidden);
                w[$"{stack}.{i}.mlp_in.weight"] = Random(2 * Mlp, Hidden);
                w[$"{stack}.{i}.mlp_out.weight"] = Random(Hidden, Mlp);
                w[$"{stack}.{i}.norm.query_norm.weight"] = IrisZTestData.Filled(1f, Hidden);
                w[$"{stack}.{i}.norm.key_norm.weight"] = IrisZTestData.Filled(1f, Hidden);
            }
        }
        return w;
    }

    private Dictionary<string, Tensor> EncoderWeights()
    {
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = Random(Vocabulary, EncoderHidden),
            ["model.norm.weight"] = IrisZTestData.Filled(1f, EncoderHidden),
        };
        for (int i = 0; i < EncoderLayers; i++)
        {
            string layer = $"model.layers.{i}";
            w[$"{layer}.input_layernorm.weight"] = IrisZTestData.Filled(1f, EncoderHidden);
            w[$"{layer}.post_attention_layernorm.weight"] = IrisZTestData.Filled(1f, EncoderHidden);
            w[$"{layer}.self_attn.q_proj.weight"] = Random(EncoderHidden, EncoderHidden);
            w[$"{layer}.self_attn.k_proj.weight"] = Random(16, EncoderHidden);
            w[$"{layer}.self_attn.v_proj.weight"] = Random(16, EncoderHidden);
            w[$"{layer}.self_attn.o_proj.weight"] = Random(EncoderHidden, EncoderHidden);
            w[$"{layer}.self_attn.q_norm.weight"] = IrisZTestData.Filled(1f, 16);
            w[$"{layer}.self_attn.k_norm.weight"] = IrisZTestData.Filled(1f, 16);
            w[$"{layer}.mlp.gate_proj.weight"] = Random(64, EncoderHidden);
            w[$"{layer}.mlp.up_proj.weight"] = Random(64, EncoderHidden);
            w[$"{layer}.mlp.down_proj.weight"] = Random(EncoderHidden, 64);
        }
        return w;
    }

    private Tensor Random(params long[] shape) => IrisZTestData.Random(_rng, shape);

    public void Dispose()
    {
        Pipeline.Dispose();
        Transformer.Dispose();
        _encoder.Dispose();
        _bnMean.Dispose();
        _bnVar.Dispose();
        Cpu.Dispose();
        _knobs.Dispose();
    }
}
