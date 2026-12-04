using System.Security.Cryptography;
using System.Text.Json;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.ModelAssets.Duo;

/// <summary>Duo's Intent protocol manifest (<c>intent_adapter/protocol_manifest.json</c>, schema <c>duplex_qwenvl_checkpoint_v1</c>) and the checks
/// upstream runs on it before an Intent loads.</summary>
/// <remarks>Transcribed from inclusionAI/Duo <c>duo/models/realization/modules/intent.py</c> at 068e357 (<c>resolve_chunk_token</c>,
/// <c>verify_tokens</c>, <c>explicit_speak_token</c>), for the in-adapter manifest: the chunk token is the only one declared and encodes to its
/// id, the manifest's frame clock (when it states one) is the codec's 17 frames at 24 fps and the chunk key is <c>708</c>, the tokenizer
/// and chat template hash to the manifest's sha256, every declared special token encodes to its id and is trained, the trained ids equal the
/// adapter's, and a declared explicit speak token matches its training option. Upstream checks the adapter files' hashes only for an external
/// manifest; this reader records them and checks them on request.</remarks>
public sealed record DuoIntentProtocolManifest
{
    public const string FileName = "protocol_manifest.json";

    /// <summary>The chunk keys each codec clock accepts (upstream's <c>allowed_ms</c>).</summary>
    private static readonly Dictionary<int, string[]> AllowedChunkKeys = new() { [4] = ["160", "166", "167"], [5] = ["208"], [17] = ["708"] };

    public required string Schema { get; init; }

    /// <summary>The hidden-state index the Realization reads (<c>h50_layer</c>), or null when the manifest does not state it.</summary>
    public int? HiddenStateLayer { get; init; }

    public required string ChunkKey { get; init; }

    public required string ChunkToken { get; init; }

    public required int ChunkTokenId { get; init; }

    public required DuoIntentToken Wait { get; init; }

    public required DuoIntentToken Blank { get; init; }

    /// <summary>The explicit speak token, or null for a checkpoint without one.</summary>
    public DuoIntentToken? Speak { get; init; }

    /// <summary>True when <c>training_options.explicit_speak_token</c> is set: every speaking chunk starts with <see cref="Speak"/>.</summary>
    public required bool ExplicitSpeak { get; init; }

    public required IReadOnlyList<DuoIntentToken> Emotions { get; init; }

    public required IReadOnlyList<int> TrainableTokenIds { get; init; }

    public string? TokenizerSha256 { get; init; }

    public string? ChatTemplateSha256 { get; init; }

    public string? AdapterModelSha256 { get; init; }

    public string? AdapterConfigSha256 { get; init; }

    /// <summary>The manifest file's own sha256 (upstream's <c>protocol_manifest_sha256</c> identity).</summary>
    public required string Sha256 { get; init; }

    /// <summary>Top-level <c>frames_per_block</c>, when stated.</summary>
    public int? FramesPerBlock { get; init; }

    /// <summary>Top-level <c>fps</c>, when stated.</summary>
    public int? Fps { get; init; }

    /// <summary>Reads a manifest file.</summary>
    /// <exception cref="InvalidDataException">A required field is missing, or the manifest declares other than one chunk token.</exception>
    public static DuoIntentProtocolManifest Read(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        using JsonDocument doc = JsonDocument.Parse(bytes);
        JsonElement root = doc.RootElement;
        JsonElement chunks = Required(root, "chunk_tokens", path);
        JsonProperty[] declared = [.. chunks.EnumerateObject()];
        // Upstream picks the only declared token when none is requested; the engine never requests one.
        if (declared.Length != 1)
            throw new InvalidDataException($"{path} declares {declared.Length} chunk tokens; exactly one is supported.");
        JsonElement specials = Required(root, "special_tokens", path);
        JsonElement options = root.TryGetProperty("training_options", out JsonElement o) ? o : default;
        bool explicitSpeak = options.ValueKind == JsonValueKind.Object && options.TryGetProperty("explicit_speak_token", out JsonElement es)
            && es.ValueKind == JsonValueKind.True;
        DuoIntentToken? speak = specials.TryGetProperty("speak", out JsonElement sp) && sp.ValueKind == JsonValueKind.Object ? Token(sp, path) : null;
        if (explicitSpeak)
        {
            DuoIntentToken? option = options.TryGetProperty("speak_token", out JsonElement st) && st.ValueKind == JsonValueKind.Object
                ? Token(st, path)
                : null;
            if (option is null || option != speak)
                throw new InvalidDataException($"{path}: training_options.speak_token differs from special_tokens.speak.");
        }
        List<DuoIntentToken> emotions = [];
        if (specials.TryGetProperty("emotions", out JsonElement em) && em.ValueKind == JsonValueKind.Object)
            emotions.AddRange(em.EnumerateObject().Select(e => Token(e.Value, path)));
        return new DuoIntentProtocolManifest
        {
            Schema = String(root, "schema") ?? "",
            HiddenStateLayer = root.TryGetProperty("h50_layer", out JsonElement h) && h.TryGetInt32(out int hv) ? hv : null,
            ChunkKey = declared[0].Name,
            ChunkToken = Token(declared[0].Value, path).Text,
            ChunkTokenId = Token(declared[0].Value, path).Id,
            Wait = Token(Required(specials, "wait", path), path),
            Blank = Token(Required(specials, "blank", path), path),
            Speak = speak,
            ExplicitSpeak = explicitSpeak,
            Emotions = emotions,
            TrainableTokenIds = [.. Required(root, "trainable_token_ids", path).EnumerateArray().Select(e => e.GetInt32())],
            TokenizerSha256 = String(root, "tokenizer_json_sha256"),
            ChatTemplateSha256 = String(root, "chat_template_sha256"),
            AdapterModelSha256 = String(root, "adapter_model_sha256"),
            AdapterConfigSha256 = String(root, "adapter_config_sha256"),
            Sha256 = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant(),
            FramesPerBlock = root.TryGetProperty("frames_per_block", out JsonElement f) && f.TryGetInt32(out int fv) ? fv : null,
            Fps = root.TryGetProperty("fps", out JsonElement p) && p.TryGetInt32(out int pv) ? pv : null,
        };
    }

    /// <summary>Runs upstream's load-time checks against the adapter folder, its tokenizer and the adapter's trained ids.</summary>
    /// <param name="framesPerBlock">The codec's frames per chunk (17 for <c>duo_5_17</c>).</param>
    /// <param name="checkAdapterFiles">Also compare the adapter files with the manifest's hashes (upstream does this for an external
    /// manifest).</param>
    /// <exception cref="InvalidDataException">A check fails; the message names it.</exception>
    public void Verify(string adapterFolder, ILlmTokenizer tokenizer, IReadOnlyCollection<int> adapterTrainableIds, int framesPerBlock = 17,
        bool checkAdapterFiles = false)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(adapterTrainableIds);
        RequireSingle(tokenizer, ChunkToken, ChunkTokenId, "chunk token");
        if ((FramesPerBlock is int frames && frames != framesPerBlock) || (Fps is int fps && fps != 24))
            throw new InvalidDataException("The Intent manifest's clock differs from the video codec.");
        if (!AllowedChunkKeys.TryGetValue(framesPerBlock, out string[]? keys) || !keys.Contains(ChunkKey))
            throw new InvalidDataException($"The Intent chunk clock '{ChunkKey}' differs from the {framesPerBlock}-frame codec.");
        CheckHash(adapterFolder, "tokenizer.json", TokenizerSha256);
        CheckHash(adapterFolder, "chat_template.jinja", ChatTemplateSha256);
        if (checkAdapterFiles)
        {
            CheckHash(adapterFolder, DuoIntentAdapterFile.WeightsFileName,
                AdapterModelSha256 ?? throw new InvalidDataException("The manifest states no adapter_model_sha256."));
            CheckHash(adapterFolder, DuoIntentAdapterFile.ConfigFileName,
                AdapterConfigSha256 ?? throw new InvalidDataException("The manifest states no adapter_config_sha256."));
        }
        List<DuoIntentToken> entries = [Wait, Blank, .. Emotions];
        if (Speak is { } speak) entries.Add(speak);
        foreach (DuoIntentToken entry in entries) RequireSingle(tokenizer, entry.Text, entry.Id, "special token");
        HashSet<int> trained = [.. adapterTrainableIds];
        if (!trained.SetEquals(TrainableTokenIds))
            throw new InvalidDataException("The Intent's trained token ids differ from the adapter config.");
        HashSet<int> seen = [];
        foreach (int id in entries.Select(e => e.Id).Append(ChunkTokenId))
        {
            if (!trained.Contains(id)) throw new InvalidDataException($"Special token {id} is not a trained token.");
            if (!seen.Add(id)) throw new InvalidDataException($"Special token ids collide at {id}.");
        }
    }

    private static void RequireSingle(ILlmTokenizer tokenizer, string text, int id, string what)
    {
        int[] ids = tokenizer.Encode(text, addSpecial: true);
        if (ids.Length != 1 || ids[0] != id)
            throw new InvalidDataException($"The Intent {what} '{text}' encodes to [{string.Join(", ", ids)}], not [{id}].");
    }

    private static void CheckHash(string folder, string file, string? expected)
    {
        if (string.IsNullOrEmpty(expected)) return;
        string path = Path.Combine(folder, file);
        using FileStream stream = File.OpenRead(path);
        string actual = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
        if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Intent protocol checksum differs: {file} hashes to {actual}, the manifest states {expected}.");
    }

    private static DuoIntentToken Token(JsonElement element, string path)
    {
        string text = String(element, "text") ?? throw new InvalidDataException($"{path}: a token declaration has no text.");
        int id = element.TryGetProperty("id", out JsonElement v) && v.TryGetInt32(out int i) ? i
            : throw new InvalidDataException($"{path}: token '{text}' has no integer id.");
        return new DuoIntentToken(text, id);
    }

    private static JsonElement Required(JsonElement element, string name, string path) =>
        element.TryGetProperty(name, out JsonElement value) ? value : throw new InvalidDataException($"{path} has no '{name}'.");

    private static string? String(JsonElement element, string name) =>
        element.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}
