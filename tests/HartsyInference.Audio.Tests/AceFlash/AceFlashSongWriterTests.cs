using System.Text;
using System.Text.Json;
using HartsyInference.Audio.Dsp;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Audio.Notation;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.AceFlash;

/// <summary>The text side of the ACE Music V1 Flash language model against upstream's own answers (<c>tests/python-reference/dump_ace_flash_stages.py</c>): prompts, plans, the
/// sampling cuts, and which prefix, seed and limit each stage run gets. No weights.</summary>
public sealed class AceFlashSongWriterTests
{
    private static readonly JsonElement Reference = JsonDocument.Parse(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "AceFlash", "stages.json"))).RootElement;

    private static IEnumerable<JsonElement> Cases(string name) => Reference.GetProperty(name).EnumerateArray();

    private static string? Text(JsonElement element, string name) =>
        element.TryGetProperty(name, out JsonElement value) && value.ValueKind != JsonValueKind.Null ? value.GetString() : null;

    [Fact]
    public void Prompts_AreByteForByteUpstreams()
    {
        foreach (JsonElement c in Cases("prompts"))
        {
            string lyrics = Text(c, "lyrics")!;
            Assert.Equal(Text(c, "chat"), AceFlashPrompt.Chat(Text(c, "caption")!, lyrics, score: false));
            Assert.Equal(Text(c, "chat_score"), AceFlashPrompt.Chat(Text(c, "caption")!, lyrics, score: true));
            Assert.Equal(c.GetProperty("instrumental").GetBoolean(), AceFlashPrompt.IsInstrumental(lyrics));
        }
        Assert.False(AceFlashPrompt.IsCut("A song", "la"));
        Assert.True(AceFlashPrompt.IsCut("A song", new string('a', AceFlashPrompt.MaxUserCharacters)));
        Assert.Throws<ArgumentException>(() => AceFlashPrompt.Chat(" \n", "la", score: false));
    }

    [Fact]
    public void Plans_ReadAndChangeAsPyYamlDoes()
    {
        foreach (JsonElement c in Cases("plans"))
        {
            AceFlashPlan plan = AceFlashPlan.Parse(Text(c, "text")!);
            JsonElement read = c.GetProperty("read");
            if (read.ValueKind == JsonValueKind.Null)
            {
                Assert.Throws<FormatException>(() => plan.Duration);
            }
            else
            {
                Assert.Equal(Text(read, "caption"), plan.Caption);
                Assert.Equal(Text(read, "bpm"), plan.Bpm);
                Assert.Equal(Text(read, "keyscale"), plan.KeyScale);
                Assert.Equal(Text(read, "timesignature"), plan.TimeSignature);
                Assert.Equal(Text(read, "language"), plan.Language);
                Assert.Equal(read.GetProperty("duration").GetDouble(), plan.Duration);
            }
            Assert.Equal(Text(c, "shortened"), plan.WithDuration(77.5).Text);
        }
        foreach (JsonElement text in Cases("malformed")) Assert.Throws<FormatException>(() => AceFlashPlan.Parse(text.GetString()!));
    }

    [Fact]
    public void GivenFields_CutThePlanWhereUpstreamCutsIt()
    {
        foreach (JsonElement c in Cases("given"))
        {
            Dictionary<string, string> given = c.GetProperty("given").EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString()!);
            Assert.Equal(Text(c, "forced"), AceFlashPlan.PrefixWithGiven(Text(c, "text")!, given));
        }
        Assert.Equal("'no'", AceFlashPlan.FormatLanguage("no"));
        Assert.Equal("en", AceFlashPlan.FormatLanguage("en"));
        Assert.Equal("12.5", AceFlashPlan.FormatNumber(12.5));
    }

    [Fact]
    public void AScoreThatStops_KeepsTheBarsUpstreamKeeps()
    {
        foreach (JsonElement c in Cases("scores")) Assert.Equal(Text(c, "bars"), AbcNotation.ThroughLastBar(Text(c, "text")!) ?? "");
    }

    [Fact]
    public void StageSettings_AreUpstreams()
    {
        JsonElement sampling = Reference.GetProperty("sampling");
        (string, AceFlashSampling)[] ours = [("plan", AceFlashSampling.Plan), ("abc", AceFlashSampling.Score), ("music", AceFlashSampling.Music)];
        foreach ((string stage, AceFlashSampling settings) in ours)
        {
            JsonElement want = sampling.GetProperty(stage);
            Assert.Equal(want.GetProperty("temperature").GetSingle(), settings.Temperature);
            Assert.Equal(want.GetProperty("top_k").GetInt32(), settings.TopK);
            Assert.Equal(want.GetProperty("top_p").GetSingle(), settings.TopP);
            Assert.Equal(want.GetProperty("penalty").GetSingle(), settings.RepetitionPenalty);
            Assert.Equal(want.GetProperty("window").GetInt32(), settings.PenaltyWindow);
            settings.Validate();
        }
    }

    /// <summary>The ids a stage may write: the plan all but music, the score only text, the music stage music and the two that end it.</summary>
    [Fact]
    public void Stages_WriteOnlyTheirOwnTokens()
    {
        AceFlashVocabulary vocabulary = new(0x3000, 0x3002, 0x3005, 0x3010);
        Assert.Equal((0, 0x3010), vocabulary.Window(AceFlashStage.Plan));
        Assert.Equal((0, 0x3000), vocabulary.Window(AceFlashStage.Score));
        foreach (AceFlashStage stage in Enum.GetValues<AceFlashStage>())
        {
            (int first, int count) = vocabulary.Window(stage);
            float[] logits = new float[count];
            vocabulary.Allow(stage, logits);
            int[] allowed = [.. Enumerable.Range(first, count).Where(id => float.IsFinite(logits[id - first]))];
            if (stage != AceFlashStage.Music) Assert.Equal(count, allowed.Length);
            else Assert.Equal([0x3000, 0x3002, .. Enumerable.Range(0x3010, AceFlashVocabulary.MusicTokens)], allowed);
        }
    }

    [Fact]
    public void Draws_FollowUpstreamsDistribution()
    {
        const int draws = 40_000, firstId = 1000;
        foreach (JsonElement c in Cases("cuts"))
        {
            AceFlashSampling sampling = new()
            {
                TopK = c.GetProperty("top_k").GetInt32(), TopP = c.GetProperty("top_p").GetSingle(), RepetitionPenalty = c.GetProperty("penalty").GetSingle(),
                PenaltyWindow = c.GetProperty("window").GetInt32(), Temperature = c.GetProperty("temperature").GetSingle(),
            };
            float[] logits = [.. c.GetProperty("logits").EnumerateArray().Select(v => v.GetSingle())];
            double[] want = [.. c.GetProperty("probs").EnumerateArray().Select(v => v.GetDouble())];
            int[] history = [.. c.GetProperty("history").EnumerateArray().Select(v => firstId + v.GetInt32())];
            int[] seen = new int[logits.Length];
            uint rng = DeterministicRng.Seed(1);
            for (int i = 0; i < draws; i++) seen[sampling.Draw(logits.ToArray(), firstId, history, ref rng) - firstId]++;
            for (int i = 0; i < want.Length; i++)
            {
                if (want[i] == 0) Assert.Equal(0, seen[i]);
                double deviation = Math.Sqrt(want[i] * (1 - want[i]) / draws);
                Assert.True(Math.Abs(seen[i] / (double)draws - want[i]) <= 5 * deviation, $"token {i}: drawn {seen[i] / (double)draws:F4}, upstream {want[i]:F4}");
            }
        }
    }

    [Fact]
    public void Stages_AskTheModelWhatUpstreamAsks()
    {
        JsonElement ids = Reference.GetProperty("ids");
        AceFlashVocabulary vocabulary = new(ids.GetProperty("text_end").GetInt32(), ids.GetProperty("turn_end").GetInt32(), ids.GetProperty("plan_end").GetInt32(),
            ids.GetProperty("first_music").GetInt32());
        foreach (JsonElement c in Cases("runs"))
        {
            string name = Text(c, "name")!;
            JsonElement options = c.GetProperty("options");
            Script model = new(vocabulary, [.. c.GetProperty("replies").EnumerateArray()]);
            AceFlashSongRequest request = new()
            {
                Caption = "A style", Lyrics = "[Verse]\nla", Seed = 77,
                Duration = options.TryGetProperty("duration", out JsonElement seconds) ? seconds.GetDouble() : null,
                Bpm = options.TryGetProperty("bpm", out JsonElement bpm) ? bpm.GetInt32() : null,
                KeyScale = Text(options, "keyscale"), TimeSignature = Text(options, "timesignature"), Language = Text(options, "language"),
                WriteScore = options.TryGetProperty("abc", out JsonElement score) && score.GetBoolean(),
            };
            AceFlashSong song = new AceFlashSongWriter(model, vocabulary).Write(request, (_, _, limit) => model.Limit = limit);
            Assert.Equal(Text(c, "plan"), song.Plan.Text);
            Assert.Equal(Text(c, "score"), song.Score);
            Assert.Equal(name is "a score that ends too soon" or "a score without an end" or "a score without a bar", song.ScoreTruncated);
            Assert.Equal(c.GetProperty("duration").GetDouble(), song.Duration);
            Assert.Equal(c.GetProperty("codes").EnumerateArray().Select(v => v.GetInt32()), song.Codes);
            List<(AceFlashStage, string, long, int)> want = [.. c.GetProperty("calls").EnumerateArray().Select(call =>
                (Text(call, "stage") switch { "plan" => AceFlashStage.Plan, "abc" => AceFlashStage.Score, _ => AceFlashStage.Music }, Text(call, "prefix")!, call.GetProperty("seed").GetInt64(),
                call.GetProperty("limit").GetInt32()))];
            Assert.True(want.SequenceEqual(model.Calls), $"{name}: asked\n{string.Join('\n', model.Calls)}\nupstream asks\n{string.Join('\n', want)}");
        }
    }

    [Fact]
    public void AStuckModel_FailsAfterThreeRestarts_AndCancellationStops()
    {
        AceFlashVocabulary vocabulary = new(0x3000, 0x3002, 0x3005, 0x3010);
        const string plan = "\"<think>\\nduration: 60\\n</think>\"";
        string stuck = $"[{string.Join(',', Enumerable.Repeat(0x3011, 16))}]";
        JsonElement[] replies = [.. JsonDocument.Parse($"[{plan},{stuck},{stuck},{stuck},{stuck}]").RootElement.EnumerateArray()];
        AceFlashSongRequest request = new() { Caption = "A style" };
        Assert.Throws<InvalidOperationException>(() => new AceFlashSongWriter(new Script(vocabulary, replies), vocabulary).Write(request));
        using CancellationTokenSource cancel = new();
        Assert.Throws<OperationCanceledException>(() => new AceFlashSongWriter(new Script(vocabulary, replies), vocabulary)
            .Write(request, (stage, written, _) => { if (stage == AceFlashStage.Music && written == 3) cancel.Cancel(); }, cancel.Token));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AceFlashSongWriter(new Script(vocabulary, replies), vocabulary).Write(request with { Duration = 601 }));
    }

    /// <summary>A score shares the model's context with the music, so a long one can end a long song early.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AScoreThatTakesTheMusicsRoom_WarnsOnce(bool score)
    {
        AceFlashVocabulary vocabulary = new(0x3000, 0x3002, 0x3005, 0x3010);
        string notes = $"X:1\nK:C\n{string.Concat(Enumerable.Repeat("C|", 4200))}";
        object[] script = score ? ["<think>\nduration: 600\n</think>", notes, new[] { 0x3011 }] : ["<think>\nduration: 600\n</think>", new[] { 0x3011 }];
        JsonElement[] replies = [.. JsonSerializer.SerializeToElement(script).EnumerateArray()];
        AceFlashSongRequest request = new() { Caption = "A style", Lyrics = new string('a', 2000), Duration = 600, WriteScore = score };
        List<string> warnings = [];
        Logs.SetLogger((level, message) => { if (level == LogLevel.Warning) lock (warnings) warnings.Add(message); });
        try
        {
            AceFlashSong song = new AceFlashSongWriter(new Script(vocabulary, replies), vocabulary).Write(request);
            Assert.Equal((score, 600), (song.ScoreTruncated, song.Duration));
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
        Assert.Equal(score ? 1 : 0, warnings.Count(message => message.Contains("ends early", StringComparison.Ordinal)));
    }

    [Fact]
    public void Requests_AreHeldToUpstreamsRules()
    {
        AceFlashVocabulary vocabulary = new(0x3000, 0x3002, 0x3005, 0x3010);
        AceFlashSongRequest request = new() { Caption = "A style" };
        void Refused(AceFlashSongRequest refused) =>
            Assert.ThrowsAny<ArgumentException>(() => new AceFlashSongWriter(new Script(vocabulary, []), vocabulary).Write(refused));
        foreach (string key in (string[])["C\nbpm: 1", "</think>", "<|im_end|>", "C #sharp", "C: minor", "'open", "N/A"]) Refused(request with { KeyScale = key });
        foreach (string code in (string[])["english", "e", "e1", "en-US"]) Refused(request with { Language = code });
        Refused(request with { Bpm = 301 });
        Refused(request with { Bpm = 0 });
        Refused(request with { Lyrics = new string('a', AceFlashPrompt.MaxUserCharacters) });

        JsonElement[] replies = [.. JsonDocument.Parse("""["duration: 60\nkeyscale: F# minor\nlanguage: en\n</think>", [12305, 12306, 12290]]""").RootElement.EnumerateArray()];
        Script model = new(vocabulary, replies);
        AceFlashSong song = new AceFlashSongWriter(model, vocabulary).Write(request with { Bpm = 300, KeyScale = " F# minor ", Language = " EN ", Lyrics = "\n\n[Verse]\nla\n\n" });
        Assert.Equal(("F# minor", "en", "300"), (song.Plan.KeyScale, song.Plan.Language, song.Plan.Bpm));
        Assert.Contains("# Lyric\n[Verse]\nla\n\n\n# Reference", model.Calls[0].Item2);
    }

    [Fact]
    public void OtherTrunks_AreRefused_AndUnusedTensorsNamed()
    {
        foreach ((int layers, bool loads) in ((int, bool)[])[(AceFlashLanguageModel.Layers, true), (AceFlashLanguageModel.Layers - 1, false), (AceFlashLanguageModel.Layers + 1, false)])
        {
            Dictionary<string, Tensor> weights = [];
            void Add(string name, params int[] shape) => weights[$"lm.{name}"] = new Tensor(new TensorShape([.. shape]), DType.F32);
            Add("embed_tokens.weight", 16, 8);
            for (int i = 0; i < layers; i++) Add($"layers.{i}.input_layernorm.weight", 8);
            Add("layers.3.self_attn.q_norm.weight", 4);
            Add("layers.3.self_attn.q_proj.weight", 16, 8);
            Add("layers.3.self_attn.k_proj.weight", 8, 8);
            for (int i = 0; i < layers; i++)
            {
                if (i % 4 == 3) continue;
                Add($"layers.{i}.linear_attn.in_proj_b.weight", 2, 8);
                Add($"layers.{i}.linear_attn.norm.weight", 4);
                Add($"layers.{i}.linear_attn.in_proj_qkv.weight", 24, 8);
                Add($"layers.{i}.linear_attn.conv1d.weight", 24, 1, 4);
            }
            if (loads) Assert.Equal(layers, AceFlashLanguageModel.ReadTrunk(weights, "lm").NumLayers);
            else Assert.Contains($"has {layers} in a row", Assert.Throws<InvalidDataException>(() => AceFlashLanguageModel.ReadTrunk(weights, "lm")).Message);
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
        string[] names =
        [
            "lm.embed_tokens.weight", "lm.projection.weight", "lm.scale", "lm.decay", "lm.initial_state.weight", "lm.layers.23.mlp.up_proj.comfy_quant", "lm.layers.0.linear_attn.A_log",
            "lm.layers.24.mlp.up_proj.weight", "lm.layers.3.mlp.gate.weight", "other.weight",
        ];
        Assert.Equal(["lm.layers.24.mlp.up_proj.weight", "lm.layers.3.mlp.gate.weight"], AceFlashLanguageModel.UnusedTensors(names, "lm"));
    }

    /// <summary>One id per character and a scripted continuation for every stage run, as the reference script has them.</summary>
    private sealed class Script(AceFlashVocabulary vocabulary, JsonElement[] replies) : IAceFlashTokenStream
    {
        private static readonly (string Literal, int Id)[] Special =
            [.. Reference.GetProperty("special").EnumerateObject().Select(p => (p.Name, p.Value.GetInt32()))];
        private int _next;

        /// <summary>The most tokens the running stage may write, as the writer last reported it.</summary>
        public int Limit { get; set; }

        public List<(AceFlashStage, string, long, int)> Calls { get; } = [];

        public int[] Encode(string text)
        {
            List<int> ids = [];
            for (int i = 0; i < text.Length;)
            {
                (string literal, int id) = Special.FirstOrDefault(s => string.CompareOrdinal(text, i, s.Literal, 0, s.Literal.Length) == 0);
                ids.Add(literal is null ? text[i] : id);
                i += literal?.Length ?? 1;
            }
            return [.. ids];
        }

        public string Decode(IReadOnlyList<int> ids)
        {
            StringBuilder text = new();
            foreach (int id in ids)
            {
                string? literal = Special.FirstOrDefault(s => s.Id == id).Literal;
                text.Append(literal ?? (vocabulary.IsMusic(id) ? $"<|{id - vocabulary.FirstMusic:D5}|>" : ((char)id).ToString()));
            }
            return text.ToString();
        }

        public IEnumerable<int> Sample(AceFlashStage stage, int[] prefix, IReadOnlyList<int> written, AceFlashSampling sampling, long seed, CancellationToken cancel)
        {
            Calls.Add((stage, Decode(prefix), seed, Limit));
            JsonElement reply = replies[_next++];
            return reply.ValueKind == JsonValueKind.String ? Encode(reply.GetString()!) : reply.EnumerateArray().Select(v => v.GetInt32());
        }
    }
}
