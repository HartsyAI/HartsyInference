using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.ChatTemplates;

/// <summary>The byte-level BPE tokenizer and Jinja chat template of a Hugging Face directory (<c>tokenizer.json</c>, <c>chat_template.jinja</c>),
/// or the plain-text completion template of a base checkpoint that ships no chat template.</summary>
public static class HfChatAssets
{
    /// <summary>The begin and end literals the directory's <c>tokenizer_config.json</c> names (<c>bos_token</c>, <c>eos_token</c>), each null when it
    /// names none or the file is absent.</summary>
    /// <exception cref="HartsyInferenceException">The file is not valid JSON.</exception>
    public static (string? Bos, string? Eos) SpecialTokenLiterals(string directory)
    {
        (string? bos, string? eos, _) = ReadTokenizerConfig(directory, readTemplate: false);
        return (bos, eos);
    }

    /// <summary>Reads the token literals and, when requested, the HF string template from the same tokenizer config.</summary>
    internal static (string? Bos, string? Eos, string? Template) ReadTokenizerConfig(string directory, bool readTemplate)
    {
        string path = Path.Combine(directory, "tokenizer_config.json");
        if (!File.Exists(path)) return (null, null, null);
        try
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
            JsonElement root = document.RootElement;
            string? source = null;
            if (readTemplate && root.TryGetProperty("chat_template", out JsonElement value) && value.ValueKind != JsonValueKind.Null)
            {
                if (value.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(source = value.GetString()))
                    throw new HartsyInferenceException($"Expected a non-empty 'chat_template' string in '{path}'.");
            }
            return (Literal(root, "bos_token"), Literal(root, "eos_token"), source);
        }
        catch (JsonException ex)
        {
            throw new HartsyInferenceException($"'{path}' is not valid JSON: {ex.Message}", ex);
        }
    }

    private static string? Literal(JsonElement root, string name)
    {
        if (!root.TryGetProperty(name, out JsonElement value)) return null;
        return value.ValueKind switch
        {
            JsonValueKind.String => value.GetString(),
            JsonValueKind.Object when value.TryGetProperty("content", out JsonElement content) && content.ValueKind == JsonValueKind.String => content.GetString(),
            _ => null,
        };
    }

    /// <summary>Loads the directory's tokenizer with <paramref name="bosToken"/> and <paramref name="eosToken"/> as its begin and end ids, and its chat template.</summary>
    /// <param name="stopIds">Ids that end generation, in addition to the end token.</param>
    /// <param name="hfWhitespace">Renders the template with transformers' <c>trim_blocks</c> and <c>lstrip_blocks</c> (see <see cref="JinjaChatTemplate"/>).</param>
    public static (ILlmTokenizer Tokenizer, IChatTemplate Template) Load(string directory, IReadOnlyList<int> stopIds, string? bosToken, string? eosToken,
        bool hfWhitespace = false) =>
        Load(directory, stopIds, bosToken, eosToken, hfWhitespace, null);

    /// <summary>Renders an already verified template when given, preserving the release's whitespace rules.</summary>
    internal static (ILlmTokenizer Tokenizer, IChatTemplate Template) Load(string directory, IReadOnlyList<int> stopIds, string? bosToken,
        string? eosToken, bool hfWhitespace, string? template)
    {
        ILlmTokenizer tokenizer = LoadTokenizer(directory, stopIds, bosToken, eosToken);
        template ??= File.ReadAllText(Path.Combine(directory, "chat_template.jinja"));
        return (tokenizer, new JinjaChatTemplate(template, hfWhitespace: hfWhitespace));
    }

    /// <summary>Loads the directory's tokenizer with <paramref name="bosToken"/> and <paramref name="eosToken"/> as its begin and end ids.</summary>
    /// <param name="stopIds">Ids that end generation, in addition to the end token.</param>
    public static ILlmTokenizer LoadTokenizer(string directory, IReadOnlyList<int> stopIds, string? bosToken, string? eosToken)
    {
        byte[] json = File.ReadAllBytes(Path.Combine(directory, "tokenizer.json"));
        // A byte-fallback BPE (Gemma, Ergo) is a different algorithm from the byte-level one; reading it as byte-level would tokenize silently wrong.
        if (HfTokenizerJson.DeclaresByteFallback(json))
            return SentencePieceBpeTokenizer.FromTokenizerJson(json, new SentencePieceBpeOptions { BosToken = bosToken, EosToken = eosToken, StopIds = stopIds });
        using MemoryStream tokenizerJson = new(json, writable: false);
        return HfTokenizerJson.LoadByteLevelBpe(tokenizerJson, stopIds, bosToken, eosToken);
    }

    /// <summary>The plain-text template for a base checkpoint with no chat template. The prompt is the message text wrapped in the special ids
    /// the directory's <c>tokenizer.json</c> post-processor adds, the same ids <c>tokenizer(prompt)</c> gives and a <c>/v1/completions</c>
    /// endpoint feeds the model.</summary>
    public static RawCompletionTemplate LoadCompletionTemplate(string directory)
    {
        using FileStream tokenizerJson = File.OpenRead(Path.Combine(directory, "tokenizer.json"));
        (int[] prefix, int[] suffix) = HfTokenizerJson.ReadSingleSequenceSpecials(tokenizerJson);
        return new RawCompletionTemplate(prefix, suffix);
    }
}
