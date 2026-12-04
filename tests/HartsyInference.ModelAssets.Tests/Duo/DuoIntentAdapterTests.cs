using System.Security.Cryptography;
using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Duo;

/// <summary>Duo's Intent adapter folder: the PEFT reader and the protocol manifest's load-time checks, on a small synthetic folder shaped like
/// the release's, and on the released <c>intent_adapter/</c> when <c>DUO_INTENT_ADAPTER_DIR</c> names it.</summary>
public sealed class DuoIntentAdapterTests : IDisposable
{
    private const string AdapterVariable = "DUO_INTENT_ADAPTER_DIR";
    private static readonly int[] Trained = [151676, 151677, 151679, 151680];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "duo-intent-adapter-" + Guid.NewGuid().ToString("N"));

    public DuoIntentAdapterTests() => Directory.CreateDirectory(_dir);

    [Fact]
    public void Reader_TakesTheReleaseLayout()
    {
        WriteAdapter(_dir);
        using DuoIntentAdapterFile adapter = DuoIntentAdapterFile.Open(_dir);
        Assert.Equal(8, adapter.Rank);
        Assert.Equal(2f, adapter.Scale);
        Assert.Equal(Trained, adapter.TrainableTokenIds);
        Assert.Equal([4L, 6L], [adapter.TokenRows.Shape[0], adapter.TokenRows.Shape[1]]);
        Assert.Equal(
            ["lm_head", "model.language_model.layers.0.self_attn.k_proj", "model.language_model.layers.0.self_attn.o_proj",
             "model.language_model.layers.0.self_attn.q_proj", "model.language_model.layers.0.self_attn.v_proj"],
            adapter.Projections.Keys.Order(StringComparer.Ordinal));
        Assert.Equal(0.5f, adapter.TokenRows.AsReadOnlySpan<float>()[0]);
    }

    [Theory]
    [InlineData("use_dora", "true")]
    [InlineData("use_rslora", "true")]
    [InlineData("bias", "\"lora_only\"")]
    [InlineData("rank_pattern", "{\"q_proj\": 4}")]
    [InlineData("modules_to_save", "[\"lm_head\"]")]
    public void Reader_RefusesWhatItCannotApply(string option, string json)
    {
        WriteAdapter(_dir, config => config[option] = JsonDocument.Parse(json).RootElement.Clone());
        Assert.Throws<InvalidDataException>(() => DuoIntentAdapterFile.Open(_dir));
    }

    [Fact]
    public void Reader_RefusesAnUnknownTensor()
    {
        WriteAdapter(_dir, extra: "base_model.model.model.visual.blocks.0.attn.qkv.weight");
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => DuoIntentAdapterFile.Open(_dir));
        Assert.Contains("visual", error.Message);
    }

    [Fact]
    public void Manifest_PassesTheReleaseChecks()
    {
        WriteAdapter(_dir);
        WriteManifest(_dir);
        DuoIntentProtocolManifest manifest = DuoIntentProtocolManifest.Read(Path.Combine(_dir, DuoIntentProtocolManifest.FileName));
        Assert.Equal("<chunk_708>", manifest.ChunkToken);
        Assert.Equal(151680, manifest.Speak?.Id);
        Assert.True(manifest.ExplicitSpeak);
        Assert.Equal(50, manifest.HiddenStateLayer);
        manifest.Verify(_dir, new TableTokenizer(), Trained, checkAdapterFiles: true);
    }

    [Fact]
    public void Manifest_RefusesAChangedTokenizer()
    {
        WriteAdapter(_dir);
        WriteManifest(_dir);
        File.AppendAllText(Path.Combine(_dir, "tokenizer.json"), " ");
        DuoIntentProtocolManifest manifest = DuoIntentProtocolManifest.Read(Path.Combine(_dir, DuoIntentProtocolManifest.FileName));
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => manifest.Verify(_dir, new TableTokenizer(), Trained));
        Assert.Contains("tokenizer.json", error.Message);
    }

    [Fact]
    public void Manifest_RefusesTrainedIdsThatDifferFromTheAdapter()
    {
        WriteAdapter(_dir);
        WriteManifest(_dir);
        DuoIntentProtocolManifest manifest = DuoIntentProtocolManifest.Read(Path.Combine(_dir, DuoIntentProtocolManifest.FileName));
        Assert.Throws<InvalidDataException>(() => manifest.Verify(_dir, new TableTokenizer(), [151676, 151677, 151679]));
    }

    [Fact]
    public void Manifest_RefusesAWrongCodecClock()
    {
        WriteAdapter(_dir);
        WriteManifest(_dir);
        DuoIntentProtocolManifest manifest = DuoIntentProtocolManifest.Read(Path.Combine(_dir, DuoIntentProtocolManifest.FileName));
        Assert.Throws<InvalidDataException>(() => manifest.Verify(_dir, new TableTokenizer(), Trained, framesPerBlock: 5));
    }

    /// <summary>The released adapter (Duo-1.0-causal-base@345945e intent_adapter): every tensor read, rank 8 alpha 16, 64 layers of q/k/v/o
    /// plus the head, four trained rows, and the manifest's hash checks against its own files.</summary>
    [DuoRealWeightsFact(AdapterVariable)]
    public void ReleasedAdapter_ReadsAndPassesItsManifest()
    {
        string folder = Environment.GetEnvironmentVariable(AdapterVariable)!;
        using DuoIntentAdapterFile adapter = DuoIntentAdapterFile.Open(folder);
        Assert.Equal(8, adapter.Rank);
        Assert.Equal(16, adapter.Alpha);
        Assert.Equal(257, adapter.Projections.Count);
        Assert.Equal(Trained, adapter.TrainableTokenIds);
        Assert.Equal([4L, 5120L], [adapter.TokenRows.Shape[0], adapter.TokenRows.Shape[1]]);
        Assert.Equal(151681, adapter.Projections["lm_head"].B.Shape[0]);
        DuoIntentProtocolManifest manifest = DuoIntentProtocolManifest.Read(Path.Combine(folder, DuoIntentProtocolManifest.FileName));
        Assert.Equal("bb650b4233bb62781208bb3e59665111455a6f6ebdcc4f0390b4ebe8729c48db", manifest.Sha256);
        using FileStream stream = File.OpenRead(Path.Combine(folder, "tokenizer.json"));
        ILlmTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);
        manifest.Verify(folder, tokenizer, [.. adapter.TrainableTokenIds], checkAdapterFiles: true);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>A small adapter with the release's options and key layout: one layer, hidden 6, q 8 rows, k/v 4, vocab 151681.</summary>
    private static void WriteAdapter(string dir, Action<Dictionary<string, JsonElement>>? edit = null, string? extra = null)
    {
        Dictionary<string, JsonElement> config = JsonSerializer.Deserialize<Dictionary<string, JsonElement>>("""
            {"peft_type": "LORA", "task_type": "CAUSAL_LM", "bias": "none", "r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
             "use_dora": false, "use_rslora": false, "fan_in_fan_out": false, "alpha_pattern": {}, "rank_pattern": {}, "exclude_modules": null,
             "modules_to_save": null, "target_modules": ["o_proj", "q_proj", "k_proj", "lm_head", "v_proj"],
             "trainable_token_indices": [151676, 151677, 151679, 151680]}
            """)!;
        edit?.Invoke(config);
        File.WriteAllText(Path.Combine(dir, DuoIntentAdapterFile.ConfigFileName), JsonSerializer.Serialize(config));
        List<Tensor> owned = [];
        Tensor F(int rows, int cols, float value)
        {
            Tensor t = new(new TensorShape(rows, cols), DType.F32);
            t.AsSpan<float>().Fill(value);
            owned.Add(t);
            return t;
        }
        const string L = "base_model.model.model.language_model.layers.0.self_attn.";
        Dictionary<string, Tensor> tensors = new()
        {
            [DuoIntentAdapterFile.TokenRowsKey] = F(4, 6, 0.5f),
            ["base_model.model.lm_head.lora_A.weight"] = F(8, 6, 0.1f),
            ["base_model.model.lm_head.lora_B.weight"] = F(151681, 8, 0.1f),
            [L + "q_proj.lora_A.weight"] = F(8, 6, 0.1f), [L + "q_proj.lora_B.weight"] = F(8, 8, 0.1f),
            [L + "k_proj.lora_A.weight"] = F(8, 6, 0.1f), [L + "k_proj.lora_B.weight"] = F(4, 8, 0.1f),
            [L + "v_proj.lora_A.weight"] = F(8, 6, 0.1f), [L + "v_proj.lora_B.weight"] = F(4, 8, 0.1f),
            [L + "o_proj.lora_A.weight"] = F(8, 8, 0.1f), [L + "o_proj.lora_B.weight"] = F(6, 8, 0.1f),
        };
        if (extra is not null) tensors[extra] = F(2, 2, 0f);
        SafeTensorsWriter.Save(Path.Combine(dir, DuoIntentAdapterFile.WeightsFileName), tensors);
        foreach (Tensor t in owned) t.Dispose();
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), "{}");
        File.WriteAllText(Path.Combine(dir, "chat_template.jinja"), "{{ messages }}");
    }

    private static void WriteManifest(string dir)
    {
        string Sha(string file) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Path.Combine(dir, file)))).ToLowerInvariant();
        string json = $$$"""
            {"schema": "duplex_qwenvl_checkpoint_v1", "h50_layer": 50,
             "adapter_config_sha256": "{{{Sha(DuoIntentAdapterFile.ConfigFileName)}}}", "adapter_model_sha256": "{{{Sha(DuoIntentAdapterFile.WeightsFileName)}}}",
             "tokenizer_json_sha256": "{{{Sha("tokenizer.json")}}}", "chat_template_sha256": "{{{Sha("chat_template.jinja")}}}",
             "chunk_clock": {"fps": 24, "frames": [17]}, "chunk_tokens": {"708": {"id": 151679, "text": "<chunk_708>"}},
             "special_tokens": {"blank": {"id": 151677, "text": "<blank>"}, "emotions": {}, "speak": {"id": 151680, "text": "<speak>"},
                                "wait": {"id": 151676, "text": "<wait>"}},
             "trainable_token_ids": [151676, 151677, 151679, 151680],
             "training_options": {"explicit_speak_token": true, "speak_token": {"id": 151680, "text": "<speak>"} } }
            """;
        File.WriteAllText(Path.Combine(dir, DuoIntentProtocolManifest.FileName), json);
    }

    /// <summary>The four protocol tokens as single ids; anything else as one id per character.</summary>
    private sealed class TableTokenizer : ILlmTokenizer
    {
        private static readonly Dictionary<string, int> Table = new()
        {
            ["<wait>"] = 151676, ["<blank>"] = 151677, ["<chunk_708>"] = 151679, ["<speak>"] = 151680,
        };

        public int[] Encode(string text, bool addSpecial) => addSpecial && Table.TryGetValue(text, out int id) ? [id] : [.. text.Select(c => (int)c)];

        public int[] EncodeOrdinary(string text) => Encode(text, false);

        public string Decode(IReadOnlyList<int> ids) => throw new NotSupportedException();

        public int? SpecialId(string token) => Table.TryGetValue(token, out int id) ? id : null;

        public int? BosId => null;

        public int? EosId => null;

        public IReadOnlyList<int> StopIds => [];

        public string? BosToken => null;

        public string? EosToken => null;
    }
}
