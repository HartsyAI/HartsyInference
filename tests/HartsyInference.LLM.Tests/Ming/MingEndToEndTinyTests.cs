using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Ming;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Bailing;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Ming;

/// <summary>The whole Ming-Image conditioning on the tiny upstream-executed fixture (commit <c>041945f5c36d20cbf0fc6debc0a810a747e19644</c>):
/// <see cref="MingConditioningEncoder.Encode"/> runs the BailingMoeV2 decoder with the query block, the bidirectional connector and the
/// directvlm stream from the fixture's <c>input_ids</c>, and is compared with <c>connector_out</c> and <c>directvlm_out</c>. It runs on the CPU.</summary>
public sealed class MingEndToEndTinyTests
{
    /// <summary>The tiny config's token ids (<c>config.json</c>: <c>image_start_token</c> 101, <c>image_patch_token</c> 100, <c>image_end_token</c> 102).</summary>
    private static readonly MingTokens TinyTokens = new(101, 100, 102);

    /// <summary>Connector bound for prompt 0 and every directvlm row: the fixture's own decoder difference, far below a real divergence.</summary>
    private const float Bound = 1e-3f;

    /// <summary>Connector bound for prompt 1 only. PR 1's known difference sits at prompt 1's row 134, a query row (a MoE routing tie at tiny size).
    /// The connector attends across all 256 query rows, so that row reaches every connector output of prompt 1; measured 8.8e-3 here, against
    /// 1.5e-4 for prompt 0. The directvlm rows of prompt 1 are real prompt rows (before the block), so they are not affected and keep <see cref="Bound"/>.</summary>
    private const float PromptOneConnectorBound = 2e-2f;

    [Fact]
    public void EncodeMatchesUpstreamOnTheTinyFixture()
    {
        long[] inputIds = I64("input_ids");   // [2, 270]
        float[] connectorWant = Npy("connector_out");   // [2, 256, 48]
        float[] directWant = Npy("directvlm_out");      // [2, 12, 64]

        using Holder holder = LoadTiny();
        using MingConditioningEncoder encoder = new(holder.Weights);
        int[] prompt0 = Row(inputIds, 0, 270);
        int[] prompt1 = Row(inputIds, 1, 265);   // 7 real rows + 258 block rows; the trailing padding is not part of the sequence
        Assert.Equal(12, MingPrompt.RealLength(prompt0, TinyTokens));
        Assert.Equal(7, MingPrompt.RealLength(prompt1, TinyTokens));

        using CpuBackend backend = new();
        MingConditioningStreams streams = encoder.Encode(backend, [prompt0, prompt1]);
        Assert.Equal(new[] { 12, 7 }, streams.DirectVlmLengths);

        float[] connector = streams.Connector.AsReadOnlySpan<float>().ToArray();
        const int rows = 256, width = 48;
        float connector0 = MaxDifference(connector.AsSpan(0, rows * width), connectorWant.AsSpan(0, rows * width));
        float connector1 = MaxDifference(connector.AsSpan(rows * width, rows * width), connectorWant.AsSpan(rows * width, rows * width));
        Console.WriteLine($"[e2e-tiny] connector max diff: prompt 0 {connector0:E3}, prompt 1 {connector1:E3}");
        Assert.True(connector0 <= Bound, $"connector stream of prompt 0 differs from upstream by {connector0}");
        Assert.True(connector1 <= PromptOneConnectorBound, $"connector stream of prompt 1 differs from upstream by {connector1}");

        float[] direct = streams.DirectVlm.AsReadOnlySpan<float>().ToArray();
        float directDiff = MaxDifference(direct, directWant);
        Console.WriteLine($"[e2e-tiny] directvlm max diff over [2, 12, 64]: {directDiff:E3}");
        Assert.True(directDiff <= Bound, $"directvlm stream differs from upstream by {directDiff}");
    }

    /// <summary>The fixture's batch row <paramref name="b"/>, its first <paramref name="length"/> ids.</summary>
    private static int[] Row(long[] ids, int b, int length)
    {
        int[] row = new int[length];
        for (int i = 0; i < length; i++) row[i] = (int)ids[b * 270 + i];
        return row;
    }

    private static float MaxDifference(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        float max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    /// <summary>The loaded tiny weights and every tensor the encoder borrows or its decoders read, released together.</summary>
    private sealed class Holder : IDisposable
    {
        public required MingConditioningWeights Weights { get; init; }
        public required List<IDisposable> Owned { get; init; }

        public void Dispose()
        {
            foreach (IDisposable d in Owned) d.Dispose();
        }
    }

    private static Holder LoadTiny()
    {
        List<IDisposable> owned = [];
        TransformerConfig textCfg = BailingMoeV2ConfigFactory.FromHuggingFace(JsonDocument.Parse(File.ReadAllText(Dir("config.json"))).RootElement);
        using (SafeTensorFile model = SafeTensorFile.Open(Dir("model.safetensors")))
        {
            float[] query = model.ReadF32("query_tokens", out int[] queryShape);
            Assert.Equal(new[] { MingPrompt.QueryRows, textCfg.HiddenSize }, queryShape);
            Dictionary<string, Tensor> comfy = BailingMoeV2TinyParityTests.ComfyTensors(model, BailingMoeV2TinyParityTests.Storage.F32);
            foreach (Tensor t in comfy.Values) owned.Add(t);
            List<Tensor> allocated = [];
            Dictionary<string, Tensor> mapped = BailingMoeV2CheckpointMapper.Map(comfy, textCfg, allocated);
            foreach (Tensor t in allocated) owned.Add(t);
            // The two decoders are built here and handed to the encoder, which disposes them; the holder releases only the tensors.
            GenericTransformer text = new(textCfg);
            text.LoadWeightsNoLmHead(mapped, "model");

            TransformerConfig connectorCfg = TinyConnector();
            Dictionary<string, Tensor> connectorWeights = Load("connector.safetensors");
            foreach (Tensor t in connectorWeights.Values) owned.Add(t);
            GenericTransformer connector = new(connectorCfg);
            connector.LoadWeightsHeadless(connectorWeights, "connector.model");

            Dictionary<string, Tensor> proj = Load("connector_proj.safetensors");
            Dictionary<string, Tensor> direct = Load("directvlm.safetensors");
            foreach (Tensor t in proj.Values) owned.Add(t);
            foreach (Tensor t in direct.Values) owned.Add(t);

            MingConditioningWeights weights = new(text, textCfg, connector, connectorCfg, query, TinyTokens,
                proj["proj_in.weight"], proj["proj_in.bias"], proj["proj_out.weight"], proj["proj_out.bias"],
                direct["proj_directvlm.0.weight"], direct["proj_directvlm.1.weight"], direct["proj_directvlm.1.bias"]);
            return new Holder { Weights = weights, Owned = owned };
        }
    }

    /// <summary>The tiny connector (<c>connector_config.json</c>): Qwen2, 2 layers, hidden 32, bidirectional.</summary>
    private static TransformerConfig TinyConnector() => new()
    {
        HiddenSize = 32, NumLayers = 2, NumHeads = 4, NumKvHeads = 2, HeadDim = 8, IntermediateSize = 64, VocabSize = 16,
        MaxPositionEmbeddings = 512, RopeTheta = 1_000_000f, RmsNormEps = 1e-6f, AttentionBias = true, TieWordEmbeddings = true,
        Bidirectional = true,
    };

    private static string Dir(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ming", name);

    private static float[] Npy(string name) => NpyReader.ReadFloat32(Dir(name + ".npy")).Data;

    private static long[] I64(string name) => NpyReader.ReadInt64(Dir(name + ".npy")).Data;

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
}
