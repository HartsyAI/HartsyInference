using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>A tiny random Clef release folder (the tiny Qwen3.5 trunk of <c>Fixtures/Clef</c> with a 263-token vocabulary, a 32-wide joint head and a
/// byte-level tokenizer) answered on the CPU backend, built through <see cref="ClefDecisionPipeline.Create"/> and opened through
/// <see cref="ClefDecisionPipeline.Open"/>. The answers must equal <c>clef_tiny_answers.json</c> byte for byte; that file was recorded before
/// the decision refactor, so a change to Clef's encoding, JSON rendering or scoring shows up here.</summary>
public sealed class ClefTinyReleaseTests : IDisposable
{
    private const int Hidden = 64;
    private const int Vocab = 263;
    private const int Width = 32;
    private const int Feedforward = 48;
    private const int ImStart = 256, ImEnd = 257, Think = 258, ThinkClose = 259;

    private const string Request = """
        {"model":"clef-tiny","state":{"user":"wants a refund, café order","order":42,"price":12.5,"ratio":0.1,"tiny":1e-05,"huge":1e16,"flags":[true,false,null]},
         "questions":{"refund":{"type":"noul","instructions":"Should we refund?"},
          "tone":{"type":"choice","instructions":"Pick a tone","criteria":{"formal":"Formal reply","casual":"Casual reply","neutral":{"note":"plain","weight":0.25}}},
          "urgency":{"type":"score","instructions":"How urgent is it?","criteria":["not urgent","somewhat","very urgent"]}}}
        """;

    private static readonly string FixtureDir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Clef");

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "clef-tiny-" + Guid.NewGuid().ToString("N"));

    public ClefTinyReleaseTests()
    {
        Directory.CreateDirectory(_directory);
        WriteRelease(_directory);
    }

    public void Dispose()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    [Fact]
    public void Create_AnswersAsRecordedBeforeTheRefactor()
    {
        string expected = File.ReadAllText(Path.Combine(FixtureDir, "clef_tiny_answers.json")).Trim();

        string answer = DecideThroughCreate(_directory);

        AssertAnswers(expected, answer);
    }

    [Fact]
    public void Open_AnswersAsRecordedBeforeTheRefactor()
    {
        string expected = File.ReadAllText(Path.Combine(FixtureDir, "clef_tiny_answers.json")).Trim();
        using CpuBackend backend = new();
        using ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(_directory);

        string answer = pipeline.Decide(backend, Request);

        AssertAnswers(expected, answer);
    }

    /// <summary>The same weights split over two shards, with a vision tensor the backbone filter must drop and the two joint-head scales
    /// stored as BF16 (1.5 and 2.0 are exact there), so Open's shard merge, key filter and dtype conversion all run.</summary>
    [Fact]
    public void Open_TwoShardsAnExtraTensorAndBf16Scales_AnswerAsRecorded()
    {
        string expected = File.ReadAllText(Path.Combine(FixtureDir, "clef_tiny_answers.json")).Trim();
        string split = Path.Combine(_directory, "split");
        Directory.CreateDirectory(split);
        WriteRelease(split, splitAndExtend: true);
        Assert.Equal(2, Directory.GetFiles(split, "model-*.safetensors").Length);
        using CpuBackend backend = new();
        using ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(split);

        string answer = pipeline.Decide(backend, Request);

        AssertAnswers(expected, answer);
    }

    /// <summary>An untied release without an <c>lm_head.weight</c> is refused with a message, before a trunk is built, and nothing stays mapped (the folder can be deleted).</summary>
    [Fact]
    public void Open_WithoutLmHead_OnAnUntiedRelease_IsRefusedAndLeavesNoFileOpen()
    {
        string untied = Path.Combine(_directory, "..", "clef-untied-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(untied);
        WriteRelease(untied, omitLmHead: true, tieWordEmbeddings: false);

        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ClefDecisionPipeline.Open(untied));

        Assert.Contains("lm_head.weight", ex.Message, StringComparison.Ordinal);
        Directory.Delete(untied, recursive: true);
        Assert.False(Directory.Exists(untied));
    }

    /// <summary>A tied release has no <c>lm_head.weight</c>: the head reads the input embedding table as the options' embeddings, and the decision runs.</summary>
    [Fact]
    public void Open_OnATiedRelease_ReadsTheInputEmbeddingTable_AndDecides()
    {
        string tied = Path.Combine(_directory, "..", "clef-tied-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tied);
        try
        {
            WriteRelease(tied, omitLmHead: true, tieWordEmbeddings: true);
            using CpuBackend backend = new();
            using ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(tied);

            string answer = pipeline.Decide(backend, Request);

            using JsonDocument parsed = JsonDocument.Parse(answer);
            Assert.True(parsed.RootElement.TryGetProperty("answers", out _) || parsed.RootElement.TryGetProperty("usage", out _));
        }
        finally
        {
            Directory.Delete(tied, recursive: true);
        }
    }

    [Fact]
    public void Open_WithACorruptHeadConfig_ThrowsAndLeavesNoFileOpen()
    {
        File.WriteAllText(Path.Combine(_directory, "joint_head_config.json"), "{\"hidden_size\": 64, \"width\":");

        Assert.ThrowsAny<JsonException>(() => ClefDecisionPipeline.Open(_directory));

        // The shards and the head were mapped before the config was read; deleting the folder fails on Windows while any is still mapped.
        Directory.Delete(_directory, recursive: true);
        Assert.False(Directory.Exists(_directory));
    }

    [Fact]
    public void Decide_AfterDispose_Throws()
    {
        using CpuBackend backend = new();
        ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(_directory);
        pipeline.Dispose();

        Assert.Throws<ObjectDisposedException>(() => pipeline.Decide(backend, Request));
    }

    [Fact]
    public void Open_WithoutTheJointHead_IsRefusedNamingTheArchitecture()
    {
        File.Delete(Path.Combine(_directory, "joint_head.safetensors"));

        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ClefDecisionPipeline.Open(_directory));

        Assert.Equal($"'{_directory}' is not a Clef release (needs config.json, joint_head.safetensors and tokenizer.json); its architecture is "
            + "'Qwen3_5ForConditionalGeneration', which no decision backend serves.", ex.Message);
    }

    [Fact]
    public void Dispose_AfterADecision_ReleasesTheCheckpointFiles()
    {
        string shard = Path.Combine(_directory, "model-00001-of-00001.safetensors");
        string head = Path.Combine(_directory, "joint_head.safetensors");
        using (CpuBackend backend = new())
        using (ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(_directory))
        {
            pipeline.Decide(backend, Request);
            if (OperatingSystem.IsWindows())
            {
                // A mapped file cannot be deleted on Windows, so the deletes below only pass once the mapping is gone.
                Exception? mapped = Record.Exception(() => File.Delete(shard));
                Assert.True(mapped is IOException or UnauthorizedAccessException, $"deleting a mapped shard gave {mapped?.GetType().Name ?? "no error"}");
            }
        }

        File.Delete(shard);
        File.Delete(head);

        Assert.False(File.Exists(shard));
        Assert.False(File.Exists(head));
    }

    /// <summary>The answers are rounded to four places; the token ids and spans pin the prompt itself, including the Python-style JSON of
    /// the state (floats such as <c>1e-05</c> and <c>1e+16</c>, non-ASCII text left unescaped).</summary>
    [Fact]
    public void Encoder_TokensAsRecordedBeforeTheRefactor()
    {
        string expected = File.ReadAllText(Path.Combine(FixtureDir, "clef_tiny_record.json")).Trim();
        GgufTokenizer tokenizer;
        using (FileStream stream = File.OpenRead(Path.Combine(_directory, "tokenizer.json")))
        {
            tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);
        }
        using JsonDocument request = JsonDocument.Parse(Request);

        ClefEncodedRecord record = new ClefRecordEncoder(tokenizer).Encode(request.RootElement);

        Assert.Equal(expected, RecordJson(record));
    }

    /// <summary>Text and integers must match exactly; the probabilities, scores and confidences are written rounded to four places, so
    /// each may differ by one unit of the last place.</summary>
    private static void AssertAnswers(string expected, string actual)
    {
        using JsonDocument want = JsonDocument.Parse(expected), got = JsonDocument.Parse(actual);
        AssertSame(want.RootElement, got.RootElement, "$");
    }

    private static void AssertSame(JsonElement want, JsonElement got, string path)
    {
        Assert.True(want.ValueKind == got.ValueKind, $"{path}: {want.ValueKind} != {got.ValueKind}");
        switch (want.ValueKind)
        {
            case JsonValueKind.Object:
                Assert.Equal(want.EnumerateObject().Select(static p => p.Name), got.EnumerateObject().Select(static p => p.Name));
                foreach (JsonProperty p in want.EnumerateObject())
                {
                    AssertSame(p.Value, got.GetProperty(p.Name), path + "." + p.Name);
                }
                break;
            case JsonValueKind.Array:
                Assert.Equal(want.GetArrayLength(), got.GetArrayLength());
                for (int i = 0; i < want.GetArrayLength(); i++)
                {
                    AssertSame(want[i], got[i], $"{path}[{i}]");
                }
                break;
            case JsonValueKind.Number when want.TryGetInt64(out long wantInt) && got.TryGetInt64(out long gotInt) && path.StartsWith("$.usage", StringComparison.Ordinal):
                Assert.True(wantInt == gotInt, $"{path}: {gotInt} != {wantInt}");
                break;
            case JsonValueKind.Number:
                double delta = Math.Abs(want.GetDouble() - got.GetDouble());
                Assert.True(delta <= 1e-4 + 1e-12, $"{path}: {got.GetDouble()} vs {want.GetDouble()}");
                break;
            default:
                Assert.Equal(want.GetRawText(), got.GetRawText());
                break;
        }
    }

    private static string RecordJson(ClefEncodedRecord record)
    {
        using MemoryStream stream = new();
        using (Utf8JsonWriter w = new(stream))
        {
            w.WriteStartObject();
            w.WriteStartArray("input_ids");
            foreach (int id in record.InputIds)
            {
                w.WriteNumberValue(id);
            }
            w.WriteEndArray();
            w.WriteStartArray("questions");
            foreach (ClefQuestionSpans q in record.Questions)
            {
                w.WriteStartObject();
                w.WriteString("id", q.QuestionId);
                w.WriteNumber("type", q.QuestionType);
                w.WriteString("question", $"{q.QuestionSpan.Start}-{q.QuestionSpan.End}");
                w.WriteString("options", string.Join(",", q.OptionSpans.Select(s => $"{s.Start}-{s.End}")));
                w.WriteString("option_ids", string.Join(",", q.OptionIds));
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WriteEndObject();
        }
        return System.Text.Encoding.UTF8.GetString(stream.ToArray());
    }

    /// <summary>Loads the folder the way the engine's Clef loader did before the refactor and answers <see cref="Request"/>.</summary>
    private static string DecideThroughCreate(string dir)
    {
        using SafeTensorsLoader shard = new();
        shard.Load(Path.Combine(dir, "model-00001-of-00001.safetensors"));
        Dictionary<string, Tensor> backbone = new(StringComparer.Ordinal);
        foreach (string name in shard.Descriptors.Keys)
        {
            if (name.StartsWith("model.language_model.", StringComparison.Ordinal) || name == "lm_head.weight")
            {
                backbone[name] = shard.GetTensor(name);
            }
        }
        using SafeTensorsLoader headLoader = new();
        headLoader.Load(Path.Combine(dir, "joint_head.safetensors"));
        Dictionary<string, Tensor> head = headLoader.Descriptors.Keys.ToDictionary(k => k, headLoader.GetTensor);
        GgufTokenizer tokenizer;
        using (FileStream stream = File.OpenRead(Path.Combine(dir, "tokenizer.json")))
        {
            tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);
        }
        Qwen35HfConfig config = Qwen35HfConfig.FromJson(File.ReadAllText(Path.Combine(dir, "config.json")));
        ClefJointHeadConfig headConfig = new() { HiddenSize = Hidden, Width = Width, RoutingLayers = 1, Layers = 1, Heads = 4, Feedforward = Feedforward };
        using ClefDecisionPipeline pipeline = ClefDecisionPipeline.Create(backbone, head, config, headConfig, tokenizer);
        using CpuBackend backend = new();
        return pipeline.Decide(backend, Request);
    }

    /// <summary>Writes the release into <paramref name="dir"/>; <paramref name="splitAndExtend"/> spreads the trunk over two shards, adds a
    /// vision tensor and stores the two exactly representable joint-head scales as BF16, leaving every value the model reads unchanged.</summary>
    internal static void WriteRelease(string dir, bool splitAndExtend = false, bool omitLmHead = false, bool? tieWordEmbeddings = null)
    {
        JsonObject config = JsonNode.Parse(File.ReadAllText(Path.Combine(FixtureDir, "qwen35_tiny_config.json")))!.AsObject();
        config["text_config"]!["vocab_size"] = Vocab;
        if (tieWordEmbeddings is bool tie)
        {
            config["text_config"]!["tie_word_embeddings"] = tie;
        }
        config["architectures"] = new JsonArray("Qwen3_5ForConditionalGeneration");
        File.WriteAllText(Path.Combine(dir, "config.json"), config.ToJsonString());
        File.WriteAllText(Path.Combine(dir, "joint_head_config.json"),
            $$"""{"hidden_size":{{Hidden}},"width":{{Width}},"routing_layers":1,"layers":1,"heads":4,"feedforward":{{Feedforward}}}""");
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), TokenizerJson());

        Random rng = new(1234);
        Dictionary<string, Tensor> trunk = new(StringComparer.Ordinal);
        try
        {
            using (SafeTensorsLoader tiny = new())
            {
                tiny.Load(Path.Combine(FixtureDir, "qwen35_tiny.safetensors"));
                foreach (string name in tiny.Descriptors.Keys.Order(StringComparer.Ordinal))
                {
                    if (name is "lm_head.weight" or "model.language_model.embed_tokens.weight")
                    {
                        continue;
                    }
                    Tensor source = tiny.GetTensor(name);
                    Tensor copy = new(source.Shape, DType.F32);
                    source.AsSpan<float>().CopyTo(copy.AsSpan<float>());
                    trunk[name] = copy;
                }
            }
            trunk["model.language_model.embed_tokens.weight"] = Random(rng, 0.4, Vocab, Hidden);
            Tensor lmHead = Random(rng, 0.4, Vocab, Hidden);
            if (omitLmHead)
            {
                lmHead.Dispose();
            }
            else
            {
                trunk["lm_head.weight"] = lmHead;
            }
            if (splitAndExtend)
            {
                trunk["model.visual.patch_embed.proj.weight"] = Random(new Random(99), 0.4, 8, 8);
                Dictionary<string, Tensor> first = trunk.Where(static kv => kv.Key.Contains(".layers.", StringComparison.Ordinal)
                    && int.Parse(kv.Key.Split('.')[3], System.Globalization.CultureInfo.InvariantCulture) < 4).ToDictionary(StringComparer.Ordinal);
                Dictionary<string, Tensor> second = trunk.Where(kv => !first.ContainsKey(kv.Key)).ToDictionary(StringComparer.Ordinal);
                SafeTensorsWriter.Save(Path.Combine(dir, "model-00001-of-00002.safetensors"), first);
                SafeTensorsWriter.Save(Path.Combine(dir, "model-00002-of-00002.safetensors"), second);
            }
            else
            {
                SafeTensorsWriter.Save(Path.Combine(dir, "model-00001-of-00001.safetensors"), trunk);
            }
        }
        finally
        {
            DisposeAll(trunk);
        }

        Dictionary<string, Tensor> head = JointHead(new Random(5678));
        try
        {
            if (splitAndExtend)
            {
                foreach (string scale in new[] { "prior_logit_scale", "joint_logit_scale" })
                {
                    Tensor f32 = head[scale];
                    head[scale] = f32.CastTo(DType.BF16);
                    f32.Dispose();
                }
            }
            SafeTensorsWriter.Save(Path.Combine(dir, "joint_head.safetensors"), head);
        }
        finally
        {
            DisposeAll(head);
        }
    }

    /// <summary>Every tensor <see cref="ClefJointHead"/> reads, with seeded random values; LayerNorm weights sit near one.</summary>
    private static Dictionary<string, Tensor> JointHead(Random rng)
    {
        Dictionary<string, Tensor> w = new(StringComparer.Ordinal);
        void Norm(string p, int dim)
        {
            w[p + ".weight"] = Random(rng, 0.2, dim, 1.0);
            w[p + ".bias"] = Random(rng, 0.2, dim);
        }
        void Attention(string p)
        {
            w[p + ".in_proj_weight"] = Random(rng, 0.4, 3 * Width, Width);
            w[p + ".in_proj_bias"] = Random(rng, 0.1, 3 * Width);
            w[p + ".out_proj.weight"] = Random(rng, 0.4, Width, Width);
            w[p + ".out_proj.bias"] = Random(rng, 0.1, Width);
        }
        Norm("hidden_norm", Hidden);
        foreach (string p in new[] { "memory_projection", "option_context_projection", "option_lexical_projection", "option_question_projection",
            "question_projection", "global_projection" })
        {
            w[p + ".weight"] = Random(rng, 0.4, Width, Hidden);
        }
        Norm("evidence_layers.0.query_norm", Width);
        Norm("evidence_layers.0.memory_norm", Width);
        Norm("evidence_layers.0.feedforward_norm", Width);
        Attention("evidence_layers.0.attention");
        w["evidence_layers.0.feedforward.0.weight"] = Random(rng, 0.4, Feedforward, Width);
        w["evidence_layers.0.feedforward.0.bias"] = Random(rng, 0.1, Feedforward);
        w["evidence_layers.0.feedforward.3.weight"] = Random(rng, 0.4, Width, Feedforward);
        w["evidence_layers.0.feedforward.3.bias"] = Random(rng, 0.1, Width);
        Norm("option_summary_norm", Width);
        w["type_embedding.weight"] = Random(rng, 0.4, 3, Width);
        Norm("layers.0.norm1", Width);
        Norm("layers.0.norm2", Width);
        Norm("layers.0.norm3", Width);
        Attention("layers.0.self_attn");
        Attention("layers.0.multihead_attn");
        w["layers.0.linear1.weight"] = Random(rng, 0.4, Feedforward, Width);
        w["layers.0.linear1.bias"] = Random(rng, 0.1, Feedforward);
        w["layers.0.linear2.weight"] = Random(rng, 0.4, Width, Feedforward);
        w["layers.0.linear2.bias"] = Random(rng, 0.1, Width);
        Norm("field_norm", Width);
        Norm("option_norm", Width);
        w["residual_scorer.0.weight"] = Random(rng, 0.4, Width, 4 * Width);
        w["residual_scorer.0.bias"] = Random(rng, 0.1, Width);
        w["residual_scorer.3.weight"] = Random(rng, 0.4, 1, Width);
        w["residual_scorer.3.bias"] = Random(rng, 0.1, 1);
        w["prior_logit_scale"] = Scalar(1.5f);
        w["joint_logit_scale"] = Scalar(2.0f);
        w["residual_gate"] = Scalar(0.3f);
        return w;
    }

    /// <summary>A byte-level tokenizer: GPT-2's 256 byte symbols, one merge, and the four control tokens Clef's prompt names.</summary>
    private static string TokenizerJson()
    {
        List<int> printable = [.. Enumerable.Range('!', '~' - '!' + 1), .. Enumerable.Range(0xA1, 0xAC - 0xA1 + 1), .. Enumerable.Range(0xAE, 0xFF - 0xAE + 1)];
        string[] symbols = new string[256];
        int shifted = 0;
        for (int b = 0; b < 256; b++)
        {
            symbols[b] = char.ConvertFromUtf32(printable.Contains(b) ? b : 256 + shifted++);
        }
        JsonObject vocab = [];
        for (int b = 0; b < 256; b++)
        {
            vocab[symbols[b]] = b;
        }
        vocab[symbols['~'] + symbols['`']] = 260;
        JsonArray added = [];
        foreach ((string literal, int id) in new[] { ("<|im_start|>", ImStart), ("<|im_end|>", ImEnd), ("<think>", Think), ("</think>", ThinkClose) })
        {
            added.Add(new JsonObject { ["id"] = id, ["content"] = literal, ["special"] = true });
        }
        return new JsonObject
        {
            ["added_tokens"] = added,
            ["model"] = new JsonObject { ["type"] = "BPE", ["vocab"] = vocab, ["merges"] = new JsonArray(symbols['~'] + " " + symbols['`']) },
        }.ToJsonString();
    }

    private static Tensor Random(Random rng, double spread, int rows, int cols)
    {
        Tensor t = new(new TensorShape(rows, cols), DType.F32);
        Fill(t.AsSpan<float>(), rng, spread, 0.0);
        return t;
    }

    private static Tensor Random(Random rng, double spread, int n, double center = 0.0)
    {
        Tensor t = new(new TensorShape(n), DType.F32);
        Fill(t.AsSpan<float>(), rng, spread, center);
        return t;
    }

    private static void Fill(Span<float> s, Random rng, double spread, double center)
    {
        for (int i = 0; i < s.Length; i++)
        {
            s[i] = (float)(center + (rng.NextDouble() - 0.5) * spread);
        }
    }

    private static Tensor Scalar(float value)
    {
        Tensor t = new(new TensorShape(1), DType.F32);
        t.AsSpan<float>()[0] = value;
        return t;
    }

    private static void DisposeAll(Dictionary<string, Tensor> tensors)
    {
        foreach (Tensor t in tensors.Values)
        {
            t.Dispose();
        }
    }
}
