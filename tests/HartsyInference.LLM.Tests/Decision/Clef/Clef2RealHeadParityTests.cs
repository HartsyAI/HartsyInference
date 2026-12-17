using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>The real Clef-2 joint head (<c>joint_head.safetensors</c>, hidden 2048, width 1024, 16 heads, 4 layers, 2 routing layers) and the real tokenizer on
/// a saved request, against <c>tests/python-reference/clef2/dump_real_head.py</c> (the release's <c>JointSchemaHead</c> and <c>encode_record</c>, torch F32 CPU). The
/// trunk is not run: the hidden rows and the output-embedding rows are the formulas of that script (float64, cast to F32), so this checks the head at its real shape and the record
/// encoding with the real tokenizer, not the Qwen4 trunk. Set <c>CLEF2_JOINT_HEAD</c> to the release's <c>joint_head.safetensors</c>; its <c>joint_head_config.json</c>,
/// <c>tiktoken.model</c>, <c>tokenizer_config.json</c> and <c>config.json</c> sit beside it.</summary>
public sealed class Clef2RealHeadParityTests(ITestOutputHelper output)
{
    private const string EnvVar = "CLEF2_JOINT_HEAD";
    private const double LogitTolerance = 1e-4;   // measured 1.8e-6 on 2026-12-16 (CPU F32 head, 455 tokens)

    [RealWeightsFact(EnvVar)]
    [Trait("Category", "Integration")]
    public void Head_OnTheRealWeights_MatchesTheReleasesPython()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(EnvVar)!)!;
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Clef2", "clef2_real_head.json")));
        using JsonDocument headJson = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "joint_head_config.json")));
        using JsonDocument modelConfig = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "config.json")));
        JsonElement hc = headJson.RootElement;
        ClefJointHeadConfig config = new()
        {
            HiddenSize = hc.GetProperty("hidden_size").GetInt32(), Width = hc.GetProperty("width").GetInt32(),
            RoutingLayers = hc.GetProperty("routing_layers").GetInt32(), Layers = hc.GetProperty("layers").GetInt32(),
            Heads = hc.GetProperty("heads").GetInt32(), Feedforward = hc.GetProperty("feedforward").GetInt32(),
        };
        int vocab = modelConfig.RootElement.GetProperty("text_config").GetProperty("vocab_size").GetInt32();

        ClefEncodedRecord record = new ClefRecordEncoder(Qwen4ReleaseTokenizer.Load(directory, vocab), normalizeNfc: false).Encode(reference.RootElement.GetProperty("request"));

        Assert.Equal(reference.RootElement.GetProperty("input_ids").EnumerateArray().Select(static e => e.GetInt32()), record.InputIds);
        using SafeTensorsLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable(EnvVar)!);
        Dictionary<string, Tensor> weights = loader.Descriptors.Keys.ToDictionary(k => k, loader.GetTensor);
        using ClefJointHead head = new(config);
        head.LoadWeights(weights);
        int seq = record.InputIds.Length, width = config.HiddenSize;
        float[] hidden = new float[seq * width];
        for (int i = 0; i < seq; i++)
        {
            for (int c = 0; c < width; c++)
            {
                hidden[i * width + c] = (float)(1.5 * Math.Sin(0.37 * i + 0.013 * c) + 0.5 * Math.Cos(0.071 * c * (1.0 + 0.01 * i)));
            }
        }
        using CpuBackend backend = new();

        float[][] logits = head.Forward(backend, hidden, seq, record.InputIds, record.Questions, token => EmbeddingRow(token, width));

        JsonElement[] expected = [.. reference.RootElement.GetProperty("questions").EnumerateArray()];
        Assert.Equal(expected.Length, logits.Length);
        double worst = 0;
        for (int q = 0; q < expected.Length; q++)
        {
            Clef2SpanAssert.Equal(expected[q], record.Questions[q]);
            double[] want = [.. expected[q].GetProperty("logits").EnumerateArray().Select(static e => e.GetDouble())];
            Assert.Equal(want.Length, logits[q].Length);
            for (int o = 0; o < want.Length; o++)
            {
                worst = Math.Max(worst, Math.Abs(want[o] - logits[q][o]));
            }
        }
        output.WriteLine($"real head, {seq} tokens, {expected.Length} questions: worst |dlogit| {worst:E2}");
        Assert.True(worst <= LogitTolerance, $"worst |dlogit| {worst:E2} exceeds {LogitTolerance:E0}");
    }

    private static float[] EmbeddingRow(int token, int width)
    {
        float[] row = new float[width];
        for (int c = 0; c < width; c++)
        {
            row[c] = (float)(0.2 * Math.Sin(0.0007 * (token + 1.0) * (c + 1.0)) + 0.1 * Math.Cos(0.31 * c + 0.002 * token));
        }
        return row;
    }
}
