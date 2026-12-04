using System.Text;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Ming;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Bailing;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Ming;

/// <summary>Ming-Image text conditioning against the tiny upstream fixtures (commit <c>041945f5c36d20cbf0fc6debc0a810a747e19644</c>): the connector,
/// the directvlm stream, the bidirectional mode, the prompt layout and the real tokenizer.</summary>
public sealed class MingConditioningTests
{
    private const float Bound = 1e-3f;

    /// <summary>The directvlm bound: the RMSNorm epsilon is 1e-5 (upstream), so the stream matches the fixture to about 4e-7.</summary>
    private const float DirectVlmBound = 1e-5f;
    private const string ComfyDir = @"E:\Models\Ming-Image\text_encoders";
    private const string ComfyTextEncoder = "ming_image_0.2_ling_mini_2.0_w4a8.safetensors";

    private static string Dir(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ming", name);

    private static float[] Npy(string name) => NpyReader.ReadFloat32(Dir(name + ".npy")).Data;

    private static long[] NpyI64(string name) => NpyReader.ReadInt64(Dir(name + ".npy")).Data;

    /// <summary>The tiny connector: Qwen2 with 2 layers, hidden 32, 4 query and 2 KV heads, QKV bias, bidirectional (connector_config.json).</summary>
    private static TransformerConfig TinyConnector() => new()
    {
        HiddenSize = 32, NumLayers = 2, NumHeads = 4, NumKvHeads = 2, HeadDim = 8, IntermediateSize = 64, VocabSize = 16,
        MaxPositionEmbeddings = 512, RopeTheta = 1_000_000f, RmsNormEps = 1e-6f, AttentionBias = true, TieWordEmbeddings = true,
        Bidirectional = true,
    };

    private static Tensor Make(float[] data, int[] shape)
    {
        Tensor t = new(new TensorShape(shape.Select(static d => (long)d).ToArray()), DType.F32);
        data.AsSpan().CopyTo(t.AsSpan<float>());
        return t;
    }

    private static Dictionary<string, Tensor> Load(string file)
    {
        using SafeTensorFile st = SafeTensorFile.Open(Dir(file));
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal);
        foreach (string key in st.Keys)
        {
            float[] data = st.ReadF32(key, out int[] shape);
            tensors[key] = Make(data, shape);
        }
        return tensors;
    }

    private static float MaxDifference(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        float max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    [Fact]
    public void ConnectorMatchesUpstreamOnTheTinyFixture()
    {
        float[] queryHidden = Npy("connector_query_hidden");   // [2, 256, 64]
        float[] expected = Npy("connector_out");               // [2, 256, 48]
        Dictionary<string, Tensor> connectorW = Load("connector.safetensors");
        Dictionary<string, Tensor> proj = Load("connector_proj.safetensors");
        TransformerConfig cfg = TinyConnector();
        using GenericTransformer connector = new(cfg);
        connector.LoadWeightsHeadless(connectorW, "connector.model");
        using CpuBackend backend = new();

        const int rows = 256, hidden = 64, connWidth = 32, outWidth = 48;
        for (int b = 0; b < 2; b++)
        {
            using Tensor input = Make(queryHidden.AsSpan(b * rows * hidden, rows * hidden).ToArray(), [1, rows, hidden]);
            using Tensor projected = new(new TensorShape(1, rows, connWidth), DType.F32);
            backend.Linear(projected, input, proj["proj_in.weight"], proj["proj_in.bias"]);
            using KvCache cache = new(cfg.NumLayers, 1, cfg.NumKvHeads, cfg.HeadDim);
            using Tensor connected = connector.ForwardEmbeds(backend, projected, rows, 0, cache, applyFinalNorm: true);
            using Tensor output = new(new TensorShape(1, rows, outWidth), DType.F32);
            backend.Linear(output, connected, proj["proj_out.weight"], proj["proj_out.bias"]);

            ReadOnlySpan<float> want = expected.AsSpan(b * rows * outWidth, rows * outWidth);
            Assert.True(MaxDifference(output.AsReadOnlySpan<float>(), want) <= Bound, $"connector stream of row {b} differs from upstream");
        }
    }

    [Fact]
    public void BidirectionalPrefillLetsEarlyRowsSeeLaterRows()
    {
        float[] queryHidden = Npy("connector_query_hidden");
        Dictionary<string, Tensor> connectorW = Load("connector.safetensors");
        TransformerConfig cfg = TinyConnector();
        using GenericTransformer bidirectional = new(cfg);
        bidirectional.LoadWeightsHeadless(connectorW, "connector.model");
        using GenericTransformer causal = new(cfg with { Bidirectional = false });
        causal.LoadWeightsHeadless(connectorW, "connector.model");
        using CpuBackend backend = new();

        const int rows = 256, hidden = 32;
        float[] first = queryHidden.AsSpan(0, rows * 64).ToArray();
        float[] changed = (float[])first.Clone();
        for (int i = (rows - 1) * 64; i < rows * 64; i++) changed[i] += 0.5f;   // only the last row differs
        foreach ((GenericTransformer model, TransformerConfig modelCfg, bool expectChange) in new[] { (bidirectional, cfg, true), (causal, cfg with { Bidirectional = false }, false) })
        {
            using Tensor a = PrefillOf(backend, model, modelCfg, first, hidden);
            using Tensor c = PrefillOf(backend, model, modelCfg, changed, hidden);
            float diff = MaxDifference(a.AsReadOnlySpan<float>()[..hidden], c.AsReadOnlySpan<float>()[..hidden]);
            if (expectChange) Assert.True(diff > 1e-6f, $"a bidirectional row 0 must see the last row (diff {diff})");
            else Assert.True(diff == 0f, "a causal row 0 must not see the last row");
        }
    }

    /// <summary>A prefill of the first <paramref name="hidden"/> columns of each of 256 rows. The connector's real input is <c>proj_in</c>'s output;
    /// slicing the fixture stands in here so the same rows reach the bidirectional and the causal model.</summary>
    private static Tensor PrefillOf(CpuBackend backend, GenericTransformer model, TransformerConfig cfg, float[] rowsOf64, int hidden)
    {
        const int rows = 256;
        float[] inp = new float[rows * hidden];
        for (int r = 0; r < rows; r++)
            for (int k = 0; k < hidden; k++) inp[r * hidden + k] = rowsOf64[r * 64 + k];
        using Tensor x = Make(inp, [1, rows, hidden]);
        using KvCache cache = new(cfg.NumLayers, 1, cfg.NumKvHeads, cfg.HeadDim);
        return model.ForwardEmbeds(backend, x, rows, 0, cache, applyFinalNorm: true);
    }

    [Fact]
    public void BidirectionalModelRefusesContinuedAndCausalOnlyPaths()
    {
        Dictionary<string, Tensor> connectorW = Load("connector.safetensors");
        TransformerConfig cfg = TinyConnector();
        using GenericTransformer model = new(cfg);
        model.LoadWeightsHeadless(connectorW, "connector.model");
        using CpuBackend backend = new();
        using Tensor x = Make(new float[4 * 32], [1, 4, 32]);
        using KvCache cache = new(cfg.NumLayers, 1, cfg.NumKvHeads, cfg.HeadDim);

        Assert.Throws<NotSupportedException>(() => model.ForwardEmbeds(backend, x, 4, 2, cache, applyFinalNorm: true));
        Assert.Throws<NotSupportedException>(() => model.ForwardBatchDecode(backend, Make(new float[32], [1, 1, 32]), [0], [cache]));
    }

    [Fact]
    public void DirectVlmMatchesUpstreamOnTheTinyFixtureIncludingBatchPadding()
    {
        float[] h5 = Npy("hidden_05"), h12 = Npy("hidden_12"), h20 = Npy("hidden_20");   // [2, 270, 64]
        long[] labels = NpyI64("labels"), attention = NpyI64("attention_mask");
        long[] maskWant = NpyI64("directvlm_mask");   // [2, 12]
        float[] expected = Npy("directvlm_out");      // [2, 12, 64]
        Dictionary<string, Tensor> directW = Load("directvlm.safetensors");
        const int rows = 270, hidden = 64;

        List<float[]> final = [], tap4 = [], tap11 = [];
        List<bool[]> kept = [];
        for (int b = 0; b < 2; b++)
        {
            final.Add(h20.AsSpan(b * rows * hidden, rows * hidden).ToArray());
            tap4.Add(h5.AsSpan(b * rows * hidden, rows * hidden).ToArray());
            tap11.Add(h12.AsSpan(b * rows * hidden, rows * hidden).ToArray());
            int[] lab = labels.AsSpan(b * rows, rows).ToArray().Select(static v => (int)v).ToArray();
            int[] att = attention.AsSpan(b * rows, rows).ToArray().Select(static v => (int)v).ToArray();
            kept.Add(MingDirectVlm.KeptRows(lab, att));
        }
        for (int b = 0; b < 2; b++)
            for (int r = 0; r < 12; r++)
                Assert.Equal(maskWant[b * 12 + r] != 0, kept[b][r]);
        Assert.Equal(12, MingDirectVlm.CutLength(kept));

        using CpuBackend backend = new();
        using Tensor output = MingDirectVlm.Stream(backend, final, tap4, tap11, kept,
            directW["proj_directvlm.0.weight"], MingConditioningEncoder.DirectVlmRmsEps, directW["proj_directvlm.1.weight"], directW["proj_directvlm.1.bias"]);
        Assert.Equal(12, output.Shape[1]);
        Assert.True(MaxDifference(output.AsReadOnlySpan<float>(), expected) <= DirectVlmBound, $"directvlm stream differs from upstream (max {MaxDifference(output.AsReadOnlySpan<float>(), expected)})");
    }

    [Fact]
    public void BatchedPromptsMatchEachPromptAloneOnItsOwnRowsAndReportTheirLengths()
    {
        Dictionary<string, Tensor> directW = Load("directvlm.safetensors");
        Tensor norm = directW["proj_directvlm.0.weight"], weight = directW["proj_directvlm.1.weight"], bias = directW["proj_directvlm.1.bias"];
        const int hidden = 64, rows = 40;
        Random rng = new(11);
        float[] Rand(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        bool[] Keep(int total, int n) => Enumerable.Range(0, total).Select(r => r < n).ToArray();

        // Two prompts with different own lengths: 12 and 7. The batch cut is 12; prompt B's rows 7..11 are batch padding.
        float[][] final = [Rand(rows * hidden), Rand(rows * hidden)];
        float[][] tap4 = [Rand(rows * hidden), Rand(rows * hidden)];
        float[][] tap11 = [Rand(rows * hidden), Rand(rows * hidden)];
        bool[][] kept = [Keep(rows, 12), Keep(rows, 7)];
        int[] lengths = kept.Select(static k => MingDirectVlm.CutLength([k])).ToArray();
        Assert.Equal(new[] { 12, 7 }, lengths);

        using CpuBackend backend = new();
        using Tensor batched = MingDirectVlm.Stream(backend, final, tap4, tap11, kept, norm, MingConditioningEncoder.DirectVlmRmsEps, weight, bias);
        float[] batchedHost = batched.AsReadOnlySpan<float>().ToArray();
        int cut = (int)batched.Shape[1];
        Assert.Equal(12, cut);

        for (int b = 0; b < 2; b++)
        {
            using Tensor alone = MingDirectVlm.Stream(backend, [final[b]], [tap4[b]], [tap11[b]], [kept[b]], norm, MingConditioningEncoder.DirectVlmRmsEps, weight, bias);
            float[] aloneHost = alone.AsReadOnlySpan<float>().ToArray();
            Assert.Equal(lengths[b], (int)alone.Shape[1]);
            for (int r = 0; r < lengths[b]; r++)
                for (int k = 0; k < 64; k++)
                    Assert.True(Math.Abs(batchedHost[(b * cut + r) * 64 + k] - aloneHost[r * 64 + k]) <= 1e-5f,
                        $"prompt {b}, row {r}, column {k}: the batched row differs from the prompt encoded alone");
        }
    }

    [Fact]
    public void ZeroedRowsProjectToTheBiasAtCutLengthsOnAndOffAMultipleOf32()
    {
        Dictionary<string, Tensor> directW = Load("directvlm.safetensors");
        Tensor bias = directW["proj_directvlm.1.bias"];
        float[] biasHost = bias.AsReadOnlySpan<float>().ToArray();
        const int hidden = 64, rows = 40;
        Random rng = new(7);
        float[] Rand(int n) => Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();

        // Prompt A keeps 12 rows (off a multiple of 32); prompt B keeps 32 rows (on). The cut is 32, so A's rows 12..31 are zeroed inside L.
        List<float[]> final = [Rand(rows * hidden), Rand(rows * hidden)];
        List<float[]> tap4 = [Rand(rows * hidden), Rand(rows * hidden)];
        List<float[]> tap11 = [Rand(rows * hidden), Rand(rows * hidden)];
        List<bool[]> kept = [Keep(rows, 12), Keep(rows, 32)];
        Assert.Equal(32, MingDirectVlm.CutLength(kept));

        using CpuBackend backend = new();
        using Tensor output = MingDirectVlm.Stream(backend, final, tap4, tap11, kept,
            directW["proj_directvlm.0.weight"], MingConditioningEncoder.DirectVlmRmsEps, directW["proj_directvlm.1.weight"], directW["proj_directvlm.1.bias"]);
        float[] o = output.AsReadOnlySpan<float>().ToArray();
        for (int r = 12; r < 32; r++)
            for (int k = 0; k < 64; k++)
                Assert.True(Math.Abs(o[(0 * 32 + r) * 64 + k] - biasHost[k]) <= 1e-5f, $"zeroed row {r} of prompt A must be the bias");
        bool[] Keep(int total, int n) => Enumerable.Range(0, total).Select(r => r < n).ToArray();
    }

    [Fact]
    public void TemplateAndQueryBlockLayout()
    {
        string text = MingPrompt.Render("a red apple");
        Assert.StartsWith("<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>a red apple<|role_end|>", text, StringComparison.Ordinal);
        Assert.EndsWith("<role>ASSISTANT</role>", text, StringComparison.Ordinal);

        int[] ids = MingPrompt.WithQueryBlock([10, 11, 12], MingTokens.Real);
        Assert.Equal(3 + 258, ids.Length);
        Assert.Equal(3, MingPrompt.RealLength(ids, MingTokens.Real));
        Assert.Equal(MingTokens.Real.ImageStart, ids[3]);
        Assert.All(ids[4..260], static id => Assert.Equal(MingTokens.Real.ImagePatch, id));
        Assert.Equal(MingTokens.Real.ImageEnd, ids[260]);
        Assert.Equal(MingDirectVlm.LabelBlock, MingDirectVlm.Labels(3, 261)[3]);
        Assert.Equal(MingDirectVlm.LabelIgnored, MingDirectVlm.Labels(3, 261)[0]);
    }

    [RequiresFileFact(ComfyDir, ComfyTextEncoder)]
    public void RealTokenizerEncodesTheTemplateAsSpecified()
    {
        using SafeTensorFile file = SafeTensorFile.Open(Path.Combine(ComfyDir, ComfyTextEncoder));
        byte[] json = file.ReadBytes("tokenizer_json");
        ILlmTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(new MemoryStream(json));
        int[] real = tokenizer.Encode(MingPrompt.Render("a red apple on a white table"), addSpecial: true);
        Assert.Equal(33, real.Length);
        Assert.Equal(157151, real[0]);
        int[] full = MingPrompt.Build(tokenizer, "a red apple on a white table");
        Assert.Equal(33 + 258, full.Length);
        Assert.Equal(33, MingPrompt.RealLength(full, MingTokens.Real));
    }

    /// <summary>A prompt that types a query-block marker is refused by name with the real tokenizer, before any id is built (the marker would
    /// otherwise become a special id and misplace the block).</summary>
    [RequiresFileFact(ComfyDir, ComfyTextEncoder)]
    public void PromptsWithQueryBlockMarkersAreRefusedByName()
    {
        using SafeTensorFile file = SafeTensorFile.Open(Path.Combine(ComfyDir, ComfyTextEncoder));
        ILlmTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(new MemoryStream(file.ReadBytes("tokenizer_json")));
        foreach (string marker in new[] { "<image>", "</image>", "<imagePatch>" })
        {
            NotSupportedException ex = Assert.Throws<NotSupportedException>(() => MingPrompt.Build(tokenizer, $"a cat {marker} on a mat"));
            Assert.Contains(marker, ex.Message, StringComparison.Ordinal);
        }
    }
}
