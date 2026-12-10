using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;

namespace HartsyInference.Diffusion.Tests;

/// <summary>An <see cref="IrisZPipeline"/>, on the CPU unless given another backend, over <see cref="IrisZTestData"/>'s tiny random transformer and VAE.
/// The text encoder is a random two-layer one that is as wide as the transformer's context.</summary>
internal sealed class IrisZPipelineFixture : IDisposable
{
    private const int EncoderMlp = 24, EncoderVocabulary = 64;

    private readonly CpuBackend _cpu = new();
    private readonly Flux2Transformer _transformer = new(IrisZTestData.Config(modalities: 4));
    private readonly Tensor _bnMean = IrisZTestData.Filled(0f, IrisZTestData.Channels);
    private readonly Tensor _bnVar = IrisZTestData.Filled(1f, IrisZTestData.Channels);
    private readonly Tensor _emptyPrompt = IrisZTestData.Random(new Random(8), 1, 5, IrisZTestData.Context);

    /// <param name="device">Runs the pipeline on this backend, which the caller owns; null runs it on the CPU.</param>
    public IrisZPipelineFixture(float skyCeiling, IBackend? device = null)
    {
        _transformer.LoadWeights(IrisZTestData.Converted(zeroModality: false));
        IrisZTestData.VaeWeights vaeWeights = new();
        VaeDecoder decoder = new(IrisZTestData.Vae);
        decoder.LoadWeights(vaeWeights);
        VaeEncoder encoder = new(IrisZTestData.Vae);
        encoder.LoadWeights(vaeWeights);
        Config = IrisZTestData.Config(modalities: 4);
        TextEncoder = new LlamaStyleEncoder(LlamaStyleEncoderConfig.Qwen3_8B with
        {
            HiddenSize = IrisZTestData.Context, NumLayers = 2, NumQueryHeads = 1, NumKvHeads = 1, HeadDim = IrisZTestData.Context,
            IntermediateSize = EncoderMlp, VocabSize = EncoderVocabulary,
        });
        TextEncoder.LoadWeights(EncoderWeights());
        Pipeline = new IrisZPipeline(device ?? _cpu, TextEncoder, _transformer, decoder, encoder, _bnMean, _bnVar, Config,
            _emptyPrompt, skyCeiling, [1]);
    }

    public Flux2Config Config { get; }

    public LlamaStyleEncoder TextEncoder { get; }

    public IrisZPipeline Pipeline { get; }

    private static Dictionary<string, Tensor> EncoderWeights()
    {
        const int hidden = IrisZTestData.Context;
        Random rng = new(12);
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = IrisZTestData.Random(rng, EncoderVocabulary, hidden),
            ["model.norm.weight"] = IrisZTestData.Filled(1f, hidden),
        };
        for (int i = 0; i < 2; i++)
        {
            string layer = $"model.layers.{i}";
            foreach (string norm in new[] { "input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm" })
                weights[$"{layer}.{norm}.weight"] = IrisZTestData.Filled(1f, hidden);
            foreach (string projection in new[] { "q_proj", "k_proj", "v_proj", "o_proj" })
                weights[$"{layer}.self_attn.{projection}.weight"] = IrisZTestData.Random(rng, hidden, hidden);
            weights[$"{layer}.mlp.gate_proj.weight"] = IrisZTestData.Random(rng, EncoderMlp, hidden);
            weights[$"{layer}.mlp.up_proj.weight"] = IrisZTestData.Random(rng, EncoderMlp, hidden);
            weights[$"{layer}.mlp.down_proj.weight"] = IrisZTestData.Random(rng, hidden, EncoderMlp);
        }
        return weights;
    }

    public void Dispose()
    {
        Pipeline.Dispose();
        _transformer.Dispose();
        TextEncoder.Dispose();
        _bnMean.Dispose();
        _bnVar.Dispose();
        _emptyPrompt.Dispose();
        _cpu.Dispose();
    }
}
