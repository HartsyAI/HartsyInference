using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.DeepseekOcr;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using System.Text.Json;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.DeepseekOcr;

/// <summary>The decoder and tokenizer on the real Unlimited-SVG checkpoint against <c>tools/parity/dump_unlimited_svg_reference.py</c> (a standalone
/// float32 transcription of the upstream text model, torch 2.6, CPU). Each test is skipped unless the files it names exist:
/// <c>HARTSY_USVG_CHECKPOINT</c> (the safetensors file; its folder holds <c>config.json</c> and <c>tokenizer.json</c>) and <c>HARTSY_USVG_REF</c>
/// (the reference file); the full-stack test also needs <c>HARTSY_USVG_FULL_STACK</c> set to any existing file, as it holds the whole decoder in F32
/// on the host (about 13 GB).</summary>
public sealed unsafe class DeepseekOcrRealWeightsTests(ITestOutputHelper output)
{
    private const int ImageTokenId = 128815;

    private static string Folder => Path.GetDirectoryName(Environment.GetEnvironmentVariable("HARTSY_USVG_CHECKPOINT")!)!;

    private static DeepseekOcrConfig Config() =>
        DeepseekOcrConfig.FromHuggingFace(JsonDocument.Parse(File.ReadAllText(Path.Combine(Folder, "config.json"))).RootElement);

    // Ids of tokenizers 0.19.1 on a copy of the checkpoint's tokenizer.json (merges rewritten as strings, which that version needs), no special tokens added.
    [RealWeightsFact("HARTSY_USVG_CHECKPOINT")]
    public void Tokenizer_GivesTheIdsOfTheTokenizersLibrary()
    {
        using FileStream json = File.OpenRead(Path.Combine(Folder, "tokenizer.json"));
        ILlmTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(json, bosToken: DeepseekOcrPrompt.BosLiteral, eosToken: DeepseekOcrPrompt.EosLiteral, plainAddedTokensAreText: true);
        Assert.Equal([125430, 28], tokenizer.Encode(" SVG:", addSpecial: false));
        Assert.Equal(
            [127993, 126942, 6900, 2272, 4771, 8396, 21, 3964, 17, 79096, 2283, 27710, 4, 126923, 18, 223, 18, 223, 1457, 223, 1457, 3320, 127951, 126854,
                47, 553, 223, 397, 462, 1059, 223, 1484, 78183, 60, 4, 126808, 5, 617, 1320, 18, 62525, 127986],
            tokenizer.Encode("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><path d=\"M10 20 L30 40.5Z\" fill=\"#ff0000\"/></svg>", addSpecial: false));
        Assert.Equal([201, 262, 127966, 126878, 67, 3320, 223, 3051, 2678, 10943, 223, 29069, 2024, 223, 91439, 3661, 127960],
            tokenizer.Encode("\n  <g id=\"a\">  text é ü 漢字 123456</g>", addSpecial: false));
        // The model's own tokens print as text: decoding the ids gives the string back, added SVG tokens included.
        string svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><path d=\"M10 20 L30 40.5Z\" fill=\"#ff0000\"/></svg>";
        Assert.Equal(svg, tokenizer.Decode(tokenizer.Encode(svg, addSpecial: false)));
        Assert.Equal(ImageTokenId, tokenizer.SpecialId(DeepseekOcrPrompt.ImageLiteral));
        Assert.Equal(0, tokenizer.SpecialId(DeepseekOcrPrompt.BosLiteral));
        Assert.Equal(1, tokenizer.SpecialId(DeepseekOcrPrompt.EosLiteral));
        Assert.Contains(1, tokenizer.StopIds);
    }

    private static int[] PromptIds(Tensor tower)
    {
        int[] ids = new int[1 + (int)tower.Shape[0] + 2];
        ids[0] = 0;
        Array.Fill(ids, ImageTokenId, 1, (int)tower.Shape[0]);
        ids[^2] = 125430;
        ids[^1] = 28;
        return ids;
    }

    /// <summary>The worst row's relative error: for each row of <paramref name="width"/> values, the L2 norm of the difference over the L2 norm of
    /// the reference row. A bound on the largest value would be set by the outlier the first token carries (a hidden value of 200 where the median is
    /// 0.04), and a small error in every ordinary token would pass under it.</summary>
    private static double WorstRowError(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, int width, out double median)
    {
        Assert.Equal(expected.Length, actual.Length);
        int rows = expected.Length / width;
        double[] errors = new double[rows];
        for (int r = 0; r < rows; r++)
        {
            double diff = 0, norm = 0;
            for (int c = 0; c < width; c++)
            {
                float a = actual[r * width + c];
                Assert.True(float.IsFinite(a), $"row {r} column {c} is not finite");
                double e = expected[r * width + c];
                diff += (e - a) * (e - a);
                norm += e * e;
            }

            errors[r] = norm == 0 ? Math.Sqrt(diff) : Math.Sqrt(diff / norm);
        }

        median = errors.OrderBy(x => x).ElementAt(rows / 2);
        return errors.Max();
    }

    /// <summary>Per-token relative error bound of a layer's hidden state (fp32 against fp32; set after the measured values in the test output).</summary>
    private const double LayerBound = 1e-4;

    /// <summary>Per-step relative error bound of the logit vector.</summary>
    private const double LogitBound = 1e-4;

    // The first two layers (the dense one and the first mixture-of-experts one) on the reference's own vision rows: each layer's hidden state.
    [RealWeightsFact("HARTSY_USVG_CHECKPOINT", "HARTSY_USVG_REF")]
    public void FirstTwoLayers_MatchTheReferenceHiddenStates()
    {
        using SafeTensorsLoader reference = new();
        reference.Load(Environment.GetEnvironmentVariable("HARTSY_USVG_REF")!);
        using IBackend backend = new CpuBackend();
        using DeepseekOcrDecoder decoder = DeepseekOcrDecoder.Open(Folder, Config(), backend: null, layerLimit: 2);
        Tensor tower = reference.GetTensor("tower_output");
        int[] ids = PromptIds(tower);
        using Tensor embeds = new(new TensorShape(1, ids.Length, 1280), DType.F32);
        decoder.Model.EmbedLookup(embeds, ids);
        VisionTokenSplice.Apply(embeds, ids, ImageTokenId, [tower]);

        Dictionary<int, float[]> taps = [];
        using FixedKvCache cache = new(2, 1, decoder.TextConfig.NumKvHeads, decoder.TextConfig.HeadDim, ids.Length + 1);
        using Tensor hidden = decoder.Model.ForwardEmbeds(backend, embeds, ids.Length, 0, cache,
            layerTap: (layer, h) => taps[layer] = h.AsReadOnlySpan<float>().ToArray());

        foreach (int layer in new[] { 0, 1 })
        {
            double worst = WorstRowError(reference.GetTensor($"layer_{layer}").AsReadOnlySpan<float>(), taps[layer], 1280, out double median);
            output.WriteLine($"layer {layer}: per-token relative error, median {median:E2}, worst {worst:E2} over {ids.Length} tokens");
            Assert.True(worst < LayerBound, $"layer {layer}: a token differs from the reference by {worst:E2} of its norm (bound {LayerBound:E1})");
        }
    }

    // The same comparison with a rope base of 9000 in place of 10000: a bound that lets it pass would not be testing the positions at all.
    [RealWeightsFact("HARTSY_USVG_CHECKPOINT", "HARTSY_USVG_REF")]
    public void FirstTwoLayers_WithAWrongRopeBase_AreCaught()
    {
        using SafeTensorsLoader reference = new();
        reference.Load(Environment.GetEnvironmentVariable("HARTSY_USVG_REF")!);
        using IBackend backend = new CpuBackend();
        DeepseekOcrConfig config = Config();
        config = config with { Text = config.Text with { RopeTheta = 9000f } };
        using DeepseekOcrDecoder decoder = DeepseekOcrDecoder.Open(Folder, config, backend: null, layerLimit: 2);
        Tensor tower = reference.GetTensor("tower_output");
        int[] ids = PromptIds(tower);
        using Tensor embeds = new(new TensorShape(1, ids.Length, 1280), DType.F32);
        decoder.Model.EmbedLookup(embeds, ids);
        VisionTokenSplice.Apply(embeds, ids, ImageTokenId, [tower]);
        float[]? layer1 = null;
        using FixedKvCache cache = new(2, 1, decoder.TextConfig.NumKvHeads, decoder.TextConfig.HeadDim, ids.Length + 1);
        using Tensor hidden = decoder.Model.ForwardEmbeds(backend, embeds, ids.Length, 0, cache,
            layerTap: (layer, h) => { if (layer == 1) layer1 = h.AsReadOnlySpan<float>().ToArray(); });

        double worst = WorstRowError(reference.GetTensor("layer_1").AsReadOnlySpan<float>(), layer1!, 1280, out double median);
        output.WriteLine($"rope base 9000, layer 1: per-token relative error, median {median:E2}, worst {worst:E2}");
        Assert.True(worst > 10 * LayerBound, $"a rope base of 9000 stays within {worst:E2} of the reference");
    }

    // The whole decoder on the host in F32: the prefill's last logits, then the reference's own greedy tokens fed back one at a time.
    [RealWeightsFact("HARTSY_USVG_CHECKPOINT", "HARTSY_USVG_REF", "HARTSY_USVG_FULL_STACK")]
    public void FullStack_PrefillAndForcedDecodeMatchTheReference()
    {
        using SafeTensorsLoader reference = new();
        reference.Load(Environment.GetEnvironmentVariable("HARTSY_USVG_REF")!);
        using IBackend backend = new CpuBackend();
        DeepseekOcrConfig config = Config();
        using DeepseekOcrDecoder decoder = DeepseekOcrDecoder.Open(Folder, config, backend: null);
        GenericTransformer model = decoder.Model;
        Tensor tower = reference.GetTensor("tower_output");
        int[] ids = PromptIds(tower);
        Tensor stepLogits = reference.GetTensor("step_logits");
        long[] tokens = reference.GetTensor("tokens").AsReadOnlySpan<long>().ToArray();
        int vocab = config.Text.VocabSize;

        using FixedKvCache cache = new(config.Text.NumLayers, 1, config.Text.NumKvHeads, config.Text.HeadDim, ids.Length + tokens.Length + 1);
        float[] LastLogits(Tensor hidden, int t)
        {
            using Tensor last = new(new TensorShape(1, 1, 1280), DType.F32);
            Buffer.MemoryCopy((float*)hidden.DataPointer + (long)(t - 1) * 1280, (void*)last.DataPointer, 1280 * 4, 1280 * 4);
            using Tensor logits = model.ProjectLogits(backend, last, 1);
            return logits.AsReadOnlySpan<float>().ToArray();
        }

        using (Tensor embeds = new(new TensorShape(1, ids.Length, 1280), DType.F32))
        {
            model.EmbedLookup(embeds, ids);
            VisionTokenSplice.Apply(embeds, ids, ImageTokenId, [tower]);
            using Tensor hidden = model.ForwardEmbeds(backend, embeds, ids.Length, 0, cache);
            float[] logits = LastLogits(hidden, ids.Length);
            CompareStep(0, stepLogits, logits, tokens[0]);
        }

        for (int s = 1; s < tokens.Length; s++)
        {
            using Tensor embed = new(new TensorShape(1, 1, 1280), DType.F32);
            model.EmbedLookup(embed, [(int)tokens[s - 1]]);
            using Tensor hidden = model.ForwardEmbeds(backend, embed, 1, ids.Length + s - 1, cache);
            CompareStep(s, stepLogits, LastLogits(hidden, 1), tokens[s]);
        }

        void CompareStep(int step, Tensor refLogits, float[] ours, long expectedToken)
        {
            ReadOnlySpan<float> expected = refLogits.AsReadOnlySpan<float>().Slice(step * vocab, vocab);
            double error = WorstRowError(expected, ours, vocab, out _);
            int top = 0;
            for (int i = 1; i < ours.Length; i++) if (ours[i] > ours[top]) top = i;
            output.WriteLine($"step {step}: reference token {expectedToken}, ours {top}, relative logit error {error:E2}");
            Assert.Equal(expectedToken, top);
            Assert.True(error < LogitBound, $"step {step} logits differ from the reference by {error:E2} of their norm (bound {LogitBound:E1})");
        }
    }
}
