using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Utilities;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The padded-prompt pipelines hand their prompt's <see cref="IrisZPrompt.Padding"/> to the text encoder: what each
/// pipeline's own encode returns is the encoder's output under the family's convention, and not its output with no padding
/// mask or with the other convention.</summary>
/// <remarks><c>PromptPaddingConventionTests</c> pins what each prompt type asks for; this pins that the pipelines use it. A
/// tiny random Qwen3-shaped encoder on the CPU: three taps of four channels fill <see cref="IrisZTestData.Context"/>.</remarks>
public sealed class PaddedPromptPipelineTests
{
    private const int Hidden = 4, Layers = 3, Vocab = 32, Valid = 5;
    private const float SameGate = 1e-6f, DifferentFloor = 1e-2f;
    private static readonly int[] Taps = [1, 2, 3];
    private static readonly int[] Ids = [5, 9, 12, 20, 7, 0, 0, 0, 0, 0, 0, 0];

    [Fact]
    public void Flux2EditEncodesWithItsPromptsPadding()
    {
        using Parts parts = new();
        using Flux2EditPipeline pipeline = new(parts.Backend, parts.Encoder, parts.Transformer, parts.Decoder, parts.VaeEncoder,
            parts.BnMean, parts.BnVar, parts.Config, Taps);

        AssertSequentialPadding(parts, pipeline.EncodePrompt(Flux2EditPipeline.CondSlot, new IrisZPrompt(Ids, Valid)));
        AssertSequentialPadding(parts, pipeline.EncodePrompt(Flux2EditPipeline.UncondSlot, new IrisZPrompt(Ids, Valid)));
    }

    [Fact]
    public void IrisZEncodesWithItsPromptsPadding()
    {
        using Parts parts = new();
        using Tensor emptyPrompt = IrisZTestData.Random(new Random(8), 1, 5, IrisZTestData.Context);
        using IrisZPipeline pipeline = new(parts.Backend, parts.Encoder, parts.Transformer, parts.Decoder, parts.VaeEncoder,
            parts.BnMean, parts.BnVar, parts.Config, emptyPrompt, skyCeiling: 1f, Taps);

        AssertSequentialPadding(parts, pipeline.EncodePrompt(IrisZPipeline.CondSlot, new IrisZPrompt(Ids, Valid)));
        AssertSequentialPadding(parts, pipeline.EncodePrompt(IrisZPipeline.UncondSlot, new IrisZPrompt(Ids, Valid)));
    }

    /// <summary>One slot must not answer a prompt with features encoded under the other convention.</summary>
    [Fact]
    public void ThePromptCacheKeysOnTheConvention()
    {
        using Parts parts = new();
        ResidentWeights denoiser = new(parts.Backend, parts.Transformer.EnumerateWeights);
        using CachedPromptTaps taps = new(parts.Backend, parts.Encoder, Taps, IrisZTestData.Context, "test");

        // The cache owns each tensor and disposes it when its slot is re-encoded, so values are read before the next miss.
        Tensor first = taps.Encode(0, Ids, TextEncoderPadding.SequentialPositions(Valid), denoiser);
        float[] sequential = Values(first);
        Assert.Same(first, taps.Encode(0, Ids, TextEncoderPadding.SequentialPositions(Valid), denoiser));
        Tensor derived = taps.Encode(0, Ids, TextEncoderPadding.MaskDerivedPositions(Valid), denoiser);
        float[] maskDerived = Values(derived);

        Assert.True(PaddingRowsGap(maskDerived, sequential) > DifferentFloor, "the slot returned the other convention's cached features");
        Assert.Same(derived, taps.Encode(0, Ids, TextEncoderPadding.MaskDerivedPositions(Valid), denoiser));
        Assert.True(PaddingRowsGap(Values(taps.Encode(0, Ids, null, denoiser)), maskDerived) > DifferentFloor,
            "the slot returned padded features for an unpadded request");
    }

    /// <summary>The pipeline's features are the encoder's under own-index padding rows, and are neither the unmasked encode nor
    /// the position-1 one. The cache owns <paramref name="fromPipeline"/>.</summary>
    private static void AssertSequentialPadding(Parts parts, Tensor fromPipeline)
    {
        float[] actual = Values(fromPipeline);
        float[] sequential = Encode(parts, TextEncoderPadding.SequentialPositions(Valid));
        float[] maskDerived = Encode(parts, TextEncoderPadding.MaskDerivedPositions(Valid));
        float[] unmasked = Encode(parts, null);

        Assert.Equal(sequential.Length, actual.Length);
        float worst = 0f;
        for (int i = 0; i < actual.Length; i++) worst = MathF.Max(worst, MathF.Abs(actual[i] - sequential[i]));
        Assert.True(worst <= SameGate, $"the pipeline's features are {worst} from the encoder's under own-index padding rows");
        Assert.True(PaddingRowsGap(actual, maskDerived) > DifferentFloor, "the pipeline encoded with every padding row at position 1");
        Assert.True(PaddingRowsGap(actual, unmasked) > DifferentFloor, "the pipeline encoded without the padding mask");
    }

    private static float[] Encode(Parts parts, TextEncoderPadding? padding)
    {
        using Tensor features = parts.Encoder.EncodeMultiLayer(parts.Backend, [Ids], Taps, interleavedLayout: false, padding);
        return Values(features);
    }

    private static float[] Values(Tensor tensor) => tensor.AsSpan<float>().ToArray();

    /// <summary>Largest difference over the padding rows, the only rows the conventions and the missing mask can move.</summary>
    private static float PaddingRowsGap(float[] a, float[] b)
    {
        int width = Taps.Length * Hidden;
        float worst = 0f;
        for (int i = Valid * width; i < a.Length; i++) worst = MathF.Max(worst, MathF.Abs(a[i] - b[i]));
        return worst;
    }

    /// <summary>A tiny encoder with weights, and the toy transformer and VAE the pipelines' constructors need.</summary>
    private sealed class Parts : IDisposable
    {
        public Parts()
        {
            Config = IrisZTestData.Config(modalities: 4);
            Transformer = new Flux2Transformer(Config);
            Transformer.LoadWeights(IrisZTestData.Converted(zeroModality: false));
            IrisZTestData.VaeWeights vaeWeights = new();
            Decoder = new VaeDecoder(IrisZTestData.Vae);
            Decoder.LoadWeights(vaeWeights);
            VaeEncoder = new VaeEncoder(IrisZTestData.Vae);
            VaeEncoder.LoadWeights(vaeWeights);
            LlamaStyleEncoderConfig config = new()
            {
                HiddenSize = Hidden,
                NumLayers = Layers,
                NumQueryHeads = 2,
                NumKvHeads = 1,
                HeadDim = 2,
                IntermediateSize = 8,
                VocabSize = Vocab,
                MaxPositionEmbeddings = 64,
                QkHeadNorm = true,
                AttentionBias = false,
            };
            Encoder = new LlamaStyleEncoder(config);
            Encoder.LoadWeights(EncoderWeights(config));
        }

        public CpuBackend Backend { get; } = new();

        public Flux2Config Config { get; }

        public Flux2Transformer Transformer { get; }

        public VaeDecoder Decoder { get; }

        public VaeEncoder VaeEncoder { get; }

        public LlamaStyleEncoder Encoder { get; }

        public Tensor BnMean { get; } = IrisZTestData.Filled(0f, IrisZTestData.Channels);

        public Tensor BnVar { get; } = IrisZTestData.Filled(1f, IrisZTestData.Channels);

        public void Dispose()
        {
            Encoder.Dispose();
            Transformer.Dispose();
            BnMean.Dispose();
            BnVar.Dispose();
            Backend.Dispose();
        }

        /// <summary>Random F32 weights under a bare Qwen3 checkpoint's names, wide enough that attention is far from uniform.</summary>
        private static Dictionary<string, Tensor> EncoderWeights(LlamaStyleEncoderConfig config)
        {
            Random rng = new(11);
            Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
            void Add(string key, float offset, float spread, params long[] dims)
            {
                Tensor tensor = new(new TensorShape(dims), DType.F32);
                Span<float> values = tensor.AsSpan<float>();
                for (int i = 0; i < values.Length; i++) values[i] = offset + (float)(rng.NextDouble() * 2 - 1) * spread;
                weights[key] = tensor;
            }

            int h = config.HiddenSize;
            Add("embed_tokens.weight", 0f, 0.8f, config.VocabSize, h);
            Add("norm.weight", 1f, 0.2f, h);
            for (int i = 0; i < config.NumLayers; i++)
            {
                string p = $"layers.{i}";
                Add($"{p}.input_layernorm.weight", 1f, 0.2f, h);
                Add($"{p}.post_attention_layernorm.weight", 1f, 0.2f, h);
                Add($"{p}.self_attn.q_proj.weight", 0f, 0.9f, config.QDim, h);
                Add($"{p}.self_attn.k_proj.weight", 0f, 0.9f, config.KvDim, h);
                Add($"{p}.self_attn.v_proj.weight", 0f, 0.9f, config.KvDim, h);
                Add($"{p}.self_attn.o_proj.weight", 0f, 0.9f, h, config.QDim);
                Add($"{p}.self_attn.q_norm.weight", 3f, 0.5f, config.HeadDim);
                Add($"{p}.self_attn.k_norm.weight", 3f, 0.5f, config.HeadDim);
                Add($"{p}.mlp.gate_proj.weight", 0f, 0.9f, config.IntermediateSize, h);
                Add($"{p}.mlp.up_proj.weight", 0f, 0.9f, config.IntermediateSize, h);
                Add($"{p}.mlp.down_proj.weight", 0f, 0.9f, h, config.IntermediateSize);
            }
            return weights;
        }
    }
}
