using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Nemotron;

/// <summary>A tiny random release folder (one 16-wide layer, a byte-level tokenizer of 256 symbols plus six control tokens) opened through
/// <see cref="NemotronDecisionPipeline.Open"/>: what the full-size checkpoint tests cannot cover cheaply. Cancellation between questions, the refusal of a read past the unscaled positions
/// before anything is scored, the label rows the answers are read from, and the refusal of a repeated JSON key.</summary>
public sealed class NemotronDecisionTinyReleaseTests : IDisposable
{
    private const int Hidden = 16;
    private const int Vocab = 263;
    private const int ImStart = 256, ImEnd = 257, Think = 258, ThinkClose = 259, Readout = 260, StateEnd = 261;

    /// <summary>Reads longer than this many tokens are refused (original_max_position_embeddings of the tiny config).</summary>
    private const int Unscaled = 1000;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "nemotron-tiny-" + Guid.NewGuid().ToString("N"));

    public NemotronDecisionTinyReleaseTests() => Directory.CreateDirectory(_directory);

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private static string[] ByteSymbols()
    {
        // GPT-2's byte-to-unicode table: printable bytes stand for themselves, the rest are shifted to 256 and up.
        List<int> printable = [.. Enumerable.Range('!', '~' - '!' + 1), .. Enumerable.Range(0xA1, 0xAC - 0xA1 + 1), .. Enumerable.Range(0xAE, 0xFF - 0xAE + 1)];
        string[] symbols = new string[256];
        int shifted = 0;
        for (int b = 0; b < 256; b++) symbols[b] = char.ConvertFromUtf32(printable.Contains(b) ? b : 256 + shifted++);
        return symbols;
    }

    private static string TokenizerJson()
    {
        JsonObject vocab = [];
        string[] symbols = ByteSymbols();
        for (int b = 0; b < 256; b++) vocab[symbols[b]] = b;
        // The reader wants at least one merge; two symbols no label or request here puts side by side keep the vocabulary at bytes plus controls.
        vocab[symbols['~'] + symbols['`']] = 262;
        (string Literal, int Id)[] specials = [("<|im_start|>", ImStart), ("<|im_end|>", ImEnd), ("<think>", Think), ("</think>", ThinkClose), ("<SPECIAL_100>", Readout), ("<SPECIAL_101>", StateEnd)];
        JsonArray added = [];
        foreach ((string literal, int id) in specials) added.Add(new JsonObject { ["id"] = id, ["content"] = literal, ["special"] = true });
        return new JsonObject { ["added_tokens"] = added, ["model"] = new JsonObject { ["type"] = "BPE", ["vocab"] = vocab, ["merges"] = new JsonArray(symbols['~'] + " " + symbols['`']) } }.ToJsonString();
    }

    private static string ConfigJson() => $$"""
        {"architectures":["NemotronForDecision"],"model_type":"ministral3","is_causal":false,"sliding_window":null,"hidden_size":{{Hidden}},"num_hidden_layers":1,
         "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"intermediate_size":32,"vocab_size":{{Vocab}},"max_position_embeddings":4096,"rms_norm_eps":1e-5,
         "attention_bias":false,"tie_word_embeddings":false,"state_end_token_id":{{StateEnd}},
         "rope_parameters":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":{{Unscaled}},"rope_theta":10000.0,"beta_fast":32.0,"beta_slow":1.0,"mscale":1.0,"mscale_all_dim":1.0} }
        """;

    private static string DecisionJson() => $$"""
        {"labels":{"choice":["A","B","C"],"score":["A","B","C"],"noul":["A","B"]},"temperature":{"choice":1.0,"score":1.0,"noul":1.0},"noul_options":["false","true"],
         "max_questions":8,"max_input_tokens":4000,"readout_token_id":{{Readout}},"state_end_token_id":{{StateEnd}},"decision_attention_layout":"state_sees_own_question"}
        """;

    private static Tensor Random(Random rng, params long[] shape)
    {
        Tensor t = new(new TensorShape(shape), DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++) s[i] = (float)((rng.NextDouble() - 0.5) * 0.4);
        return t;
    }

    private static Tensor Ones(int n)
    {
        Tensor t = new(new TensorShape(n), DType.F32);
        t.AsSpan<float>().Fill(1f);
        return t;
    }

    /// <summary>Writes the release; <paramref name="head"/> replaces the random <c>lm_head</c> when given.</summary>
    private void WriteRelease(Tensor? head = null)
    {
        File.WriteAllText(Path.Combine(_directory, "config.json"), ConfigJson());
        File.WriteAllText(Path.Combine(_directory, "decision.json"), DecisionJson());
        File.WriteAllText(Path.Combine(_directory, "tokenizer.json"), TokenizerJson());
        Random rng = new(7);
        Dictionary<string, Tensor> w = new()
        {
            ["model.embed_tokens.weight"] = Random(rng, Vocab, Hidden),
            ["lm_head.weight"] = head ?? Random(rng, Vocab, Hidden),
            ["model.norm.weight"] = Ones(Hidden),
            ["model.layers.0.input_layernorm.weight"] = Ones(Hidden),
            ["model.layers.0.post_attention_layernorm.weight"] = Ones(Hidden),
            ["model.layers.0.self_attn.q_proj.weight"] = Random(rng, 16, Hidden),
            ["model.layers.0.self_attn.k_proj.weight"] = Random(rng, 8, Hidden),
            ["model.layers.0.self_attn.v_proj.weight"] = Random(rng, 8, Hidden),
            ["model.layers.0.self_attn.o_proj.weight"] = Random(rng, Hidden, 16),
            ["model.layers.0.mlp.gate_proj.weight"] = Random(rng, 32, Hidden),
            ["model.layers.0.mlp.up_proj.weight"] = Random(rng, 32, Hidden),
            ["model.layers.0.mlp.down_proj.weight"] = Random(rng, Hidden, 32),
        };
        try
        {
            SafeTensorsWriter.Save(Path.Combine(_directory, "model.safetensors"), w);
        }
        finally
        {
            foreach (Tensor t in w.Values) t.Dispose();
        }
    }

    private static string Request(params string[] questions)
    {
        StringBuilder sb = new("""{"state":"a short state","questions":{""");
        for (int i = 0; i < questions.Length; i++)
        {
            if (i > 0) sb.Append(',');
            sb.Append($"\"q{i}\":{{\"type\":\"noul\",\"instructions\":{JsonSerializer.Serialize(questions[i])}}}");
        }
        return sb.Append("}}").ToString();
    }

    [Fact]
    public void ALongSecondQuestion_IsRefusedBeforeTheFirstIsScored()
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        int scored = 0;

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            pipeline.Decide(new CpuBackend(), Request("short", new string((char)120, Unscaled + 100)), CancellationToken.None, _ => scored++));

        Assert.Equal(0, scored);
        Assert.Contains("q1", ex.Message, StringComparison.Ordinal);
        Assert.Contains($"{Unscaled}", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ARequestWithinTheLimit_IsScoredQuestionByQuestion()
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        List<int> order = [];

        string answer = pipeline.Decide(new CpuBackend(), Request("one", "two"), CancellationToken.None, order.Add);

        Assert.Equal([0, 1], order);
        using JsonDocument doc = JsonDocument.Parse(answer);
        Assert.Equal(["q0", "q1"], doc.RootElement.GetProperty("answers").EnumerateObject().Select(static p => p.Name).ToArray());
    }

    [Fact]
    public void Cancelling_AfterTheFirstQuestion_StopsBeforeTheSecondIsScored()
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        using CancellationTokenSource cts = new();
        List<int> scored = [];

        Assert.Throws<OperationCanceledException>(() => pipeline.Decide(new CpuBackend(), Request("one", "two", "three"), cts.Token, i =>
        {
            scored.Add(i);
            cts.Cancel();
        }));

        Assert.Equal([0], scored);
    }

    [Fact]
    public void ACancelledToken_ScoresNothing()
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        using CancellationTokenSource cts = new();
        cts.Cancel();
        int scored = 0;

        Assert.ThrowsAny<OperationCanceledException>(() => pipeline.Decide(new CpuBackend(), Request("one"), cts.Token, _ => scored++));

        Assert.Equal(0, scored);
    }

    [Fact]
    public void TheLabelRows_AreTheOnesOfTheLabelTokens()
    {
        // Rows A and B of lm_head are +v and -v and every other row is zero: the two options' logits are then +s and -s whatever the trunk computes, and an option whose label row is zero scores 0.
        Random rng = new(11);
        Tensor head = new(new TensorShape(Vocab, Hidden), DType.F32);
        Span<float> rows = head.AsSpan<float>();
        for (int j = 0; j < Hidden; j++)
        {
            float v = (float)(rng.NextDouble() + 0.5);
            rows['A' * Hidden + j] = v;
            rows['B' * Hidden + j] = -v;
        }
        WriteRelease(head);
        head.Dispose();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        string choice = """{"state":"s","questions":{"q":{"type":"choice","instructions":"which","criteria":{"first":"x","second":"y","third":"z"}}}}""";

        string answer = pipeline.Decide(new CpuBackend(), choice, CancellationToken.None);

        using JsonDocument doc = JsonDocument.Parse(answer);
        JsonElement probabilities = doc.RootElement.GetProperty("answers").GetProperty("q").GetProperty("probabilities");
        double first = probabilities.GetProperty("first").GetDouble(), second = probabilities.GetProperty("second").GetDouble(), third = probabilities.GetProperty("third").GetDouble();
        // softmax(s, -s, 0): first = e^s / (e^s + e^-s + 1), second = e^-s / (...), third = 1 / (...): third^2 * ... leaves first * second = third^2 (e^s * e^-s = 1).
        Assert.Equal(third * third, first * second, 3);
        Assert.Equal(1.0, first + second + third, 3);
    }

    [Fact]
    public void ALabelThatIsNotOneToken_IsRefusedWhenTheReleaseIsOpened()
    {
        WriteRelease();
        File.WriteAllText(Path.Combine(_directory, "decision.json"), DecisionJson().Replace("\"noul\":[\"A\",\"B\"]", "\"noul\":[\"A\",\"" + ((char)0x100) + ((char)0x101) + "\"]"));

        Assert.ThrowsAny<Exception>(() => NemotronDecisionPipeline.Open(_directory));
    }

    [Theory]
    [InlineData("""{"state":"s","questions":{"q":{"type":"choice","instructions":"i","criteria":{"a":"x","a":"y"}}}}""")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"noul","instructions":"i"},"q":{"type":"noul","instructions":"j"}}}""")]
    [InlineData("""{"state":{"k":1,"k":2},"questions":{"q":{"type":"noul","instructions":"i"}}}""")]
    [InlineData("""{"state":[{"deep":{"k":1,"k":2}}],"questions":{"q":{"type":"noul","instructions":"i"}}}""")]
    public void ARepeatedJsonKey_IsRefusedBeforeAnythingIsRead(string request)
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        int scored = 0;

        ArgumentException ex = Assert.Throws<ArgumentException>(() => pipeline.Decide(new CpuBackend(), request, CancellationToken.None, _ => scored++));

        Assert.Equal(0, scored);
        Assert.Contains("twice", ex.Message, StringComparison.Ordinal);
    }
}
