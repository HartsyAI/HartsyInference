using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary><see cref="Ideogram4Pipeline"/> on the CPU over the Ideogram 4.6 tiny transformer (<see cref="Ideogram46ParityTests"/>), a random
/// 36-layer text encoder and a random 32-channel VAE: the pipeline's image must equal the same stages run one by one, for 4.6 with and
/// without references and for Ideogram 4's guided pair. Also the checkpoint layouts 4.6 ships in. Synthetic weights only.</summary>
public sealed class Ideogram46PipelineTests : IDisposable
{
    private const int Size = 256, EncoderHidden = 16, LlmDim = 13 * EncoderHidden, Seed = 5;
    private static readonly int[] Prompt = [3, 9, 27, 5, 11];
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ideogram46");

    private static readonly Ideogram4Config Tiny = Ideogram4Config.V46 with
    {
        EmbDim = 64, NumLayers = 2, NumHeads = 2, IntermediateSize = 96, AdalnDim = 16, LlmFeaturesDim = LlmDim, MropeSection = (6, 5, 5),
    };

    private static readonly LlamaStyleEncoderConfig EncoderConfig = LlamaStyleEncoderConfig.Qwen3_VL_8B with
    {
        HiddenSize = EncoderHidden, NumLayers = 36, NumQueryHeads = 2, NumKvHeads = 1, HeadDim = 8, IntermediateSize = 32, VocabSize = 64,
    };

    private readonly IDisposable _f32 = KnobProfile.Create("ideogram46-pipeline").With(EngineKnobs.DitF16, false).Push();
    private readonly CpuBackend _backend = new();
    private readonly SafeTensorsLoader _weights = new();
    private readonly LlamaStyleEncoder _encoder;
    private readonly VaeDecoder _decoder;
    private readonly VaeEncoder _vaeEncoder;
    private readonly ITestOutputHelper output;

    public Ideogram46PipelineTests(ITestOutputHelper output)
    {
        this.output = output;
        _weights.Load(Path.Combine(Dir, "weights.safetensors"));
        _encoder = new LlamaStyleEncoder(EncoderConfig);
        _encoder.LoadWeights(EncoderWeights(EncoderConfig.VocabSize));
        VaeConfig vae = IrisZTestData.Vae with { LatentChannels = 32 };
        IrisZTestData.VaeWeights vaeWeights = new(latentChannels: 32);
        _decoder = new VaeDecoder(vae);
        _decoder.LoadWeights(vaeWeights);
        _vaeEncoder = new VaeEncoder(vae);
        _vaeEncoder.LoadWeights(vaeWeights);
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void AnEditRunsTheReferencesThroughTheTransformer()
    {
        using Ideogram4Transformer transformer = Load(Tiny);
        using Ideogram4Pipeline pipeline = new(_backend, _encoder, transformer, null, _decoder, _vaeEncoder, Tiny);
        using Tensor first = IrisZTestData.Random(new Random(1), 1, 3, 256, 320);
        using Tensor second = IrisZTestData.Random(new Random(2), 1, 3, 384, 256);
        Ideogram4SamplerPreset preset = Ideogram4SamplerPreset.V46Turbo12 with { NumSteps = 3 };

        byte[] edit = pipeline.GenerateFromTokens(Prompt, Request(), preset, references: [first, second]).rgbData;
        Assert.Equal(Expected(transformer, null, preset, first, second), edit);

        // The transformer caches the projected references: the next request must not see the last one's.
        byte[] swapped = pipeline.GenerateFromTokens(Prompt, Request(), preset, references: [second, first]).rgbData;
        Assert.NotEqual(edit, swapped);
        byte[] plain = pipeline.GenerateFromTokens(Prompt, Request(), preset).rgbData;
        Assert.Equal(Expected(transformer, null, preset), plain);
        Assert.NotEqual(edit, plain);
    }

    /// <summary>Encoding a reference frees the device's activations. Text features whose only copy is there would turn to zeros, and the edit
    /// would ignore its prompt: plain and weighted prompts must give the CPU's image with and without a reference.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void TheTextReachesTheTransformerOnCuda()
    {
        using Tensor reference = IrisZTestData.Random(new Random(1), 1, 3, 256, 320);
        Ideogram4SamplerPreset preset = Ideogram4SamplerPreset.V46Turbo12 with { NumSteps = 3 };
        using CudaBackend cuda = GpuDevices.OpenCuda();
        List<string> wrong = [];
        foreach ((bool weighted, bool edit) in new[] { (false, false), (true, false), (false, true), (true, true) })
        {
            byte[] expected = Run(_backend, Prompt, weighted, edit), other = Run(_backend, [40, 41, 42, 43, 44], weighted, edit);
            double error = Difference(expected, Run(cuda, Prompt, weighted, edit)), apart = Difference(expected, other);
            string line = FormattableString.Invariant($"weighted {weighted}, reference {edit}: CUDA {error:F3} levels from the CPU, another prompt {apart:F3}");
            output.WriteLine(line);
            if (error >= apart / 5) wrong.Add(line);
        }
        Assert.Empty(wrong);

        byte[] Run(Core.Backends.IBackend backend, int[] prompt, bool weighted, bool edit)
        {
            using Ideogram4Transformer transformer = Load(Tiny);
            using Ideogram4Pipeline pipeline = new(backend, _encoder, transformer, null, _decoder, _vaeEncoder, Tiny);
            WeightedTokenSequence sequence = new(prompt, weighted ? [1f, 3f, 0.2f, 1f, 2f] : [1f, 1f, 1f, 1f, 1f]);
            return pipeline.GenerateFromTokens(prompt, Request(), preset, promptWeights: sequence, references: edit ? [reference] : null).rgbData;
        }
    }

    private static double Difference(byte[] a, byte[] b) => a.Zip(b, (x, y) => (double)Math.Abs(x - y)).Average();

    [Fact]
    public void IdeogramFourStillRunsItsGuidedPair()
    {
        Ideogram4Config four = Tiny with { RefInChannels = 0 };
        using Ideogram4Transformer conditional = Load(four);
        using Ideogram4Transformer unconditional = Load(four, scale: 0.5f);
        using Ideogram4Pipeline pipeline = new(_backend, _encoder, conditional, unconditional, _decoder, _vaeEncoder, four);
        Ideogram4SamplerPreset preset = Ideogram4SamplerPreset.Turbo12 with { NumSteps = 3, GuidanceSchedule = [3f, 7f, 7f] };

        Assert.Equal(Expected(conditional, unconditional, preset), pipeline.GenerateFromTokens(Prompt, Request(), preset).rgbData);

        using Tensor reference = IrisZTestData.Random(new Random(1), 1, 3, 256, 256);
        Assert.Throws<NotSupportedException>(() => pipeline.GenerateFromTokens(Prompt, Request(), preset, references: [reference]));
        Assert.Throws<ArgumentException>(() => pipeline.GenerateFromTokens(Prompt, Request(), Ideogram4SamplerPreset.V46Turbo12));
    }

    /// <summary>A request with an adapter runs the caption the magic prompt writes, with the seed both used, and reports it.</summary>
    [Theory]
    [Trait("Category", "SyntheticSmoke")]
    [InlineData(false)]
    [InlineData(true)]
    public void TheMagicPromptsCaptionIsWhatRuns(bool edit)
    {
        const string caption = "{\"high_level_description\":\"a red fox\"}";
        StubMagicPrompt stub = new(caption);
        using Ideogram4RecipePipeline recipe = Recipe(Tiny, folder => { Assert.Equal("adapter", folder); return stub; });
        ImageData source = new() { Rgb = [.. Enumerable.Range(0, Size * Size * 3).Select(i => (byte)(i * 7))], Width = Size, Height = Size };
        ImageRequest plain = new() { Prompt = "a fox", ReferenceImages = edit ? [source] : null };
        ImageRequest request = plain with { Extra = new Dictionary<string, object> { [RequestExtras.MagicPromptAdapter] = "adapter" } };

        ImageResult expanded = Generate(recipe, request);

        Assert.Equal(("a fox", Size, Size, edit ? 1 : 0, (ulong)expanded.Seed), Assert.Single(stub.Calls));
        Assert.True(stub.Disposed);
        Assert.Equal((caption, "7 in, 3 out"), (expanded.Meta["magic_prompt"], expanded.Meta["magic_prompt_tokens"]));
        Assert.Equal(Generate(recipe, plain with { Prompt = caption, Seed = expanded.Seed }).Rgb, expanded.Rgb);

        ImageResult written = Generate(recipe, plain with { Seed = expanded.Seed });
        Assert.NotEqual(written.Rgb, expanded.Rgb);
        Assert.False(written.Meta.ContainsKey("magic_prompt"));
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void TheMagicPromptLeavesACaptionAloneAndRefusesRegions()
    {
        using Ideogram4RecipePipeline recipe = Recipe(Tiny, _ => throw new InvalidOperationException("opened"));
        ImageRequest request = new() { Prompt = "{\"high_level_description\":\"a fox\"}", Seed = Seed, Extra = new Dictionary<string, object> { [RequestExtras.MagicPromptAdapter] = "adapter" } };
        Assert.False(Generate(recipe, request).Meta.ContainsKey("magic_prompt"));
        Assert.Throws<NotSupportedException>(() => Generate(recipe, request with { Prompt = "a street <region:0,0,0.5,1> a red car" }));
        Assert.Equal("opened", Assert.Throws<InvalidOperationException>(() => Generate(recipe, request with { Prompt = "a fox" })).Message);
    }

    /// <summary>Ideogram 4 through its recipe: the preset its steps pick, and a magic prompt adapter ignored with a warning.</summary>
    [Fact]
    public void IdeogramFourRunsThePromptAsWritten()
    {
        Ideogram4Config four = Tiny with { RefInChannels = 0 };
        using Ideogram4RecipePipeline recipe = Recipe(four, _ => throw new InvalidOperationException("opened"));
        ImageRequest plain = new() { Prompt = "a fox", Seed = Seed };
        ImageRequest request = plain with { Extra = new Dictionary<string, object> { [RequestExtras.MagicPromptAdapter] = "adapter" } };

        ImageResult image = Generate(recipe, request, steps: 12);

        Assert.Equal(("ideogram4", "V4_TURBO_12", "tiny.safetensors", Seed), (image.Meta["arch"], image.Meta["preset"], image.Meta["transformer"], image.Seed));
        Assert.Equal(Generate(recipe, plain, steps: 12).Rgb, image.Rgb);
        Assert.NotEqual(Generate(recipe, plain with { Prompt = "a street at night" }, steps: 12).Rgb, image.Rgb);
        Assert.Contains("Ideogram 4.6", Ideogram4RecipePipeline.IgnoredMagicPrompt(request));
        Assert.Null(Ideogram4RecipePipeline.IgnoredMagicPrompt(plain));
    }

    private static ImageResult Generate(Ideogram4RecipePipeline recipe, ImageRequest request, int steps = 3) =>
        recipe.Generate(request, new ImageEffectiveSettings { Width = Size, Height = Size, Steps = steps, CfgScale = 1f }, null, CancellationToken.None);

    /// <summary>The recipe's pipeline over the tiny model, with an encoder that has the real vocabulary.</summary>
    private Ideogram4RecipePipeline Recipe(Ideogram4Config config, Func<string, IIdeogram46MagicPrompt> open)
    {
        const int vocabulary = 151_936;
        LlamaStyleEncoder encoder = new(EncoderConfig with { VocabSize = vocabulary });
        encoder.LoadWeights(EncoderWeights(vocabulary));
        Ideogram4Transformer conditional = Load(config);
        Ideogram4Transformer? unconditional = config.SupportsReferences ? null : Load(config, scale: 0.5f);
        Ideogram4Pipeline pipeline = new(_backend, encoder, conditional, unconditional, _decoder, _vaeEncoder, config);
        return new Ideogram4RecipePipeline(pipeline, new Qwen3Tokenizer(config.MaxTextTokens), encoder, conditional, unconditional, []) { OpenMagicPrompt = open, CheckpointName = "tiny.safetensors" };
    }

    private sealed class StubMagicPrompt(string caption) : IIdeogram46MagicPrompt
    {
        public List<(string Prompt, int Width, int Height, int References, ulong Seed)> Calls { get; } = [];

        public bool Disposed { get; private set; }

        public int TokensIn => 7;

        public int TokensOut => 3;

        public string Expand(string prompt, int width, int height, IReadOnlyList<ImageData> references, ulong seed, CancellationToken cancel = default)
        {
            Calls.Add((prompt, width, height, references.Count, seed));
            return caption;
        }

        public void Dispose() => Disposed = true;
    }

    [Fact]
    [Trait("Category", "SyntheticSmoke")]
    public void TooManyReferenceTokensOrAnOffGridReferenceAreRefused()
    {
        using Ideogram4Transformer transformer = Load(Tiny);
        using Ideogram4Pipeline pipeline = new(_backend, _encoder, transformer, null, _decoder, _vaeEncoder, Tiny with { MaxReferenceTokens = 100 });
        using Tensor reference = IrisZTestData.Random(new Random(1), 1, 3, 256, 256);
        using Tensor offGrid = IrisZTestData.Random(new Random(1), 1, 3, 256, 272);
        Assert.Contains("128 tokens", Assert.Throws<ArgumentException>(
            () => pipeline.GenerateFromTokens(Prompt, Request(), references: [reference, reference])).Message);
        Assert.Contains("272x256", Assert.Throws<ArgumentException>(() => pipeline.GenerateFromTokens(Prompt, Request(), references: [offGrid])).Message);
    }

    [Fact]
    public void ABlockScaleGridWithAsManyValuesAsRowsIsNotReadAsRowScales()
    {
        // 256 x 16384 in 128 x 128 blocks: a 2 x 128 grid, 256 values for 256 rows.
        using Tensor weight = new(new TensorShape(256, 16384), DType.F8E4M3), grid = new(new TensorShape(2, 128), DType.F32), rows = new(new TensorShape(256, 1), DType.F32);
        weight.AsSpan<byte>().Clear();
        grid.AsSpan<float>().Fill(1f);
        rows.AsSpan<float>().Fill(1f);
        Dictionary<string, Tensor> With(Tensor scale) => new() { ["layers.0.w.weight"] = weight, ["layers.0.w.weight_scale"] = scale };
        Assert.Contains("non-scalar scale", Assert.Throws<HartsyInferenceException>(() => CheckpointConvertUtils.ApplyFp8ScaledDequant(With(grid))).Message);
        using Tensor widened = CheckpointConvertUtils.ApplyFp8ScaledDequant(With(rows))["layers.0.w.weight"];
        Assert.Equal(DType.BF16, widened.DType);
    }

    [Fact]
    public void Fp8WithRowScalesWidensToTheReferencesBf16Weight()
    {
        using SafeTensorsLoader fixture = new();
        fixture.Load(Path.Combine(Dir, "reference.safetensors"));
        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(new Dictionary<string, Tensor>
        {
            ["layers.0.feed_forward.w2.weight"] = fixture.GetTensor("fp8.weight"),
            ["layers.0.feed_forward.w2.weight_scale"] = fixture.GetTensor("fp8.weight_scale"),
        });
        Tensor widened = Assert.Single(folded).Value;
        using Tensor expected = fixture.GetTensor("fp8.expected");
        Assert.Equal(DType.BF16, widened.DType);
        Assert.Equal(expected.Shape, widened.Shape);
        Assert.Equal(expected.AsReadOnlySpan<ushort>().ToArray(), widened.AsReadOnlySpan<ushort>().ToArray());
    }

    [Fact]
    public void TheDiffusersSplitAttentionFusesToTheSameWeights()
    {
        Dictionary<string, Tensor> fused = _weights.GetAllTensors();
        Dictionary<string, Tensor> split = new(StringComparer.Ordinal);
        foreach ((string key, Tensor tensor) in fused)
        {
            if (key.EndsWith(".attention.qkv.weight", StringComparison.Ordinal))
            {
                long rows = tensor.Shape[0] / 3;
                string prefix = key[..^"qkv.weight".Length];
                split[prefix + "to_q.weight"] = tensor.SliceRows(0, rows);
                split[prefix + "to_k.weight"] = tensor.SliceRows(rows, rows);
                split[prefix + "to_v.weight"] = tensor.SliceRows(2 * rows, rows);
            }
            else
            {
                split[key.Replace(".attention.o.weight", ".attention.to_out.0.weight", StringComparison.Ordinal)] = tensor;
            }
        }
        CheckpointConvertUtils.FuseSplitAttention(split, outputName: "o", queryNormName: "norm_q", keyNormName: "norm_k");

        Assert.Equal(fused.Keys.Order(StringComparer.Ordinal), split.Keys.Order(StringComparer.Ordinal));
        foreach ((string key, Tensor tensor) in fused)
            Assert.Equal(tensor.AsReadOnlySpan<ushort>().ToArray(), split[key].AsReadOnlySpan<ushort>().ToArray());
    }

    public void Dispose()
    {
        _encoder.Dispose();
        _weights.Dispose();
        _backend.Dispose();
        _f32.Dispose();
    }

    private static TextToImageRequest Request() => new() { Prompt = "", NegativePrompt = "", Width = Size, Height = Size, Steps = 3, CfgScale = 1f, Seed = Seed };

    /// <summary>The image the stages give when run one by one: encode, pack the references, integrate, denormalize, decode.</summary>
    private byte[] Expected(Ideogram4Transformer transformer, Ideogram4Transformer? unconditional, Ideogram4SamplerPreset preset, params Tensor[] references)
    {
        const int grid = Size / 16;
        using Tensor features = _encoder.EncodeMultiLayer(_backend, [Prompt], Ideogram4Config.QwenActivationLayersHf, interleavedLayout: true);
        (int Rows, int Columns)[] grids = [.. references.Select(r => ((int)r.Shape[2] / 32, (int)r.Shape[3] / 32))];
        int referenceRows = grids.Sum(g => g.Rows * g.Columns);
        using Tensor? packed = references.Length == 0 ? null : new Tensor(new TensorShape(1, referenceRows, 512), DType.F32);
        int offset = 0;
        for (int i = 0; i < references.Length; i++)
        {
            using Tensor latent = _vaeEncoder.Encode(_backend, references[i]);
            using Tensor tokens = Ideogram4LatentOps.PatchifyToTokens(latent, grids[i].Rows, grids[i].Columns, 4);
            Ideogram4LatentOps.ApplyInverseLatentNorm(tokens, 4);
            tokens.AsReadOnlySpan<float>().CopyTo(packed!.AsSpan<float>()[offset..]);
            offset += (int)tokens.ElementCount;
        }
        using Tensor positions = Ideogram4SequenceLayout.BuildPositionIds(Prompt.Length, grids, grid, grid);
        using Tensor imagePositions = Ideogram4SequenceLayout.BuildPositionIds(0, [], grid, grid);
        int[] roles = Ideogram4SequenceLayout.BuildIndicator(Prompt.Length, referenceRows, grid * grid);
        int[] imageRoles = Ideogram4SequenceLayout.BuildIndicator(0, 0, grid * grid);
        LogitNormalSchedule schedule = LogitNormalSchedule.ForResolution(Size, Size, preset.Mu, preset.Std, preset.Alpha);
        float[] steps = LogitNormalSchedule.MakeStepIntervals(preset.NumSteps);
        using Tensor z = SeedGenerator.CreateNoise(new TensorShape(1, grid * grid, 128), Seed);
        for (int i = preset.NumSteps - 1; i >= 0; i--)
        {
            float t = schedule.Map(steps[i + 1]), delta = schedule.Map(steps[i]) - t;
            using Tensor cond = transformer.Forward(_backend, features, z, t, positions, roles, null, referenceTokens: packed);
            using Tensor? uncond = unconditional?.Forward(_backend, null, z, t, imagePositions, imageRoles, null);
            float guidance = preset.UsesGuidance ? preset.GuidanceSchedule[i] : 1f;
            ((Core.Backends.IBackend)_backend).GuidedEulerStep(z, cond, uncond ?? cond, Core.Backends.Guidance.GuidedEulerSpec.Lerp(guidance, delta));
        }
        Ideogram4LatentOps.ApplyLatentNorm(z);
        using Tensor vaeInput = Ideogram4LatentOps.Unpatchify(z, grid, grid, 2);
        using Tensor image = _decoder.DecodeTiled(_backend, vaeInput);
        return ImagePostProcessor.TensorToRgbBytes(image);
    }

    /// <summary>The fixture's transformer with random text projections sized for the tiny encoder.</summary>
    private Ideogram4Transformer Load(Ideogram4Config config, float scale = 1f)
    {
        Random rng = new(21);
        Dictionary<string, Tensor> weights = _weights.GetAllTensors();
        weights["llm_cond_norm.weight"] = IrisZTestData.Filled(1f, LlmDim);
        weights["llm_cond_proj.weight"] = IrisZTestData.Random(rng, config.EmbDim, LlmDim);
        if (!config.SupportsReferences)
        {
            foreach (string key in weights.Keys.Where(k => k.StartsWith("ref", StringComparison.Ordinal)).ToList()) weights.Remove(key);
        }
        if (scale != 1f)
        {
            Tensor output = weights["final_layer.linear.weight"].CastTo(DType.F32);
            foreach (ref float value in output.AsSpan<float>()) value *= scale;
            weights["final_layer.linear.weight"] = output;
        }
        Ideogram4Transformer transformer = new(config);
        transformer.LoadWeights(weights);
        return transformer;
    }

    private static Dictionary<string, Tensor> EncoderWeights(int vocabulary)
    {
        Random rng = new(31);
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = IrisZTestData.Random(rng, vocabulary, EncoderHidden),
            ["model.norm.weight"] = IrisZTestData.Filled(1f, EncoderHidden),
        };
        for (int i = 0; i < 36; i++)
        {
            string p = $"model.layers.{i}";
            weights[$"{p}.self_attn.q_proj.weight"] = IrisZTestData.Random(rng, 16, EncoderHidden);
            weights[$"{p}.self_attn.k_proj.weight"] = IrisZTestData.Random(rng, 8, EncoderHidden);
            weights[$"{p}.self_attn.v_proj.weight"] = IrisZTestData.Random(rng, 8, EncoderHidden);
            weights[$"{p}.self_attn.o_proj.weight"] = IrisZTestData.Random(rng, EncoderHidden, 16);
            weights[$"{p}.self_attn.q_norm.weight"] = IrisZTestData.Filled(1f, 8);
            weights[$"{p}.self_attn.k_norm.weight"] = IrisZTestData.Filled(1f, 8);
            weights[$"{p}.input_layernorm.weight"] = IrisZTestData.Filled(1f, EncoderHidden);
            weights[$"{p}.post_attention_layernorm.weight"] = IrisZTestData.Filled(1f, EncoderHidden);
            weights[$"{p}.mlp.gate_proj.weight"] = IrisZTestData.Random(rng, 32, EncoderHidden);
            weights[$"{p}.mlp.up_proj.weight"] = IrisZTestData.Random(rng, 32, EncoderHidden);
            weights[$"{p}.mlp.down_proj.weight"] = IrisZTestData.Random(rng, EncoderHidden, 32);
        }
        return weights;
    }
}
