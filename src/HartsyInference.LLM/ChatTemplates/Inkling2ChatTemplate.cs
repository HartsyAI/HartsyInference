using System.Globalization;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.ChatTemplates;

/// <summary>Inkling 2's typed messages, tool schemas and per-conversation thinking level, rendered by the checkpoint's Jinja.</summary>
public sealed class Inkling2ChatTemplate(string source, bool prependBos = false) : IChatTemplate
{
    private readonly JinjaChatTemplate _template = new(source, prependBos, hfWhitespace: true, renderImageBlocks: true);

    /// <inheritdoc/>
    public string Name => "inkling2";

    /// <inheritdoc/>
    public string? Source => _template.Source;

    /// <summary>Loads an Inkling 2 tokenizer and chat template from Hugging Face files. Base checkpoints use raw completions.</summary>
    public static (ILlmTokenizer Tokenizer, IChatTemplate Template) Load(string directory)
    {
        (string? bos, string? eos, string? template) = HfChatAssets.ReadTokenizerConfig(directory, readTemplate: true);
        ILlmTokenizer tokenizer = HfChatAssets.LoadTokenizer(directory, HfStopIds.Read(directory, null), bos, eos ?? "<|content_model_end_sampling|>");
        string path = Path.Combine(directory, "chat_template.jinja");
        if (File.Exists(path)) template = File.ReadAllText(path);
        return (tokenizer, template is null ? HfChatAssets.LoadCompletionTemplate(directory) : new Inkling2ChatTemplate(template));
    }

    /// <summary>Parses the engine's standard efforts or one of Inkling's additional names and fractional levels.</summary>
    public static (int? Effort, double? InklingLevel) ParseEffort(string? value)
    {
        if (value is null) return (null, null);
        switch (value)
        {
            case "none": return (null, 0);
            case "minimal": return (null, 0.1);
            case "medium": return (null, 0.7);
            case "xhigh": return (null, 0.99);
        }
        if (double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double level) && level is >= 0 and <= 0.99)
            return (null, level);
        int effort = EncodeOptions.ParseReasoningEffort(value);
        // The generic encoder uses 50 and 75 for low and high. Keep the literal percentage
        // for Inkling and the original integer for other models until the template is known.
        if (value is not ("low" or "high") && effort is EncodeOptions.LowReasoningEffort or EncodeOptions.HighReasoningEffort)
            return (effort, effort / 100d);
        return (effort, null);
    }

    /// <inheritdoc/>
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking = null)
        => Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools: null);

    /// <inheritdoc/>
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools) => Encode(tokenizer, messages, addGenerationPrompt, enableThinking, tools, reasoningEffort: null);

    /// <inheritdoc/>
    public int[] Encode(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools, int? reasoningEffort)
    {
        double? level = reasoningEffort switch
        {
            null => null,
            EncodeOptions.LowReasoningEffort => 0.2,
            EncodeOptions.HighReasoningEffort => 0.9,
            EncodeOptions.MaxReasoningEffort => 0.99,
            >= 0 and <= 99 => reasoningEffort / 100d,
            _ => throw new ArgumentOutOfRangeException(nameof(reasoningEffort)),
        };
        return EncodeLevel(tokenizer, messages, addGenerationPrompt, enableThinking, tools, level);
    }

    /// <summary>Encodes with the model's native level in [0, 0.99]. Explicit thinking-off selects zero even if an effort is supplied.</summary>
    public int[] EncodeLevel(ILlmTokenizer tokenizer, IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt, bool? enableThinking,
        IReadOnlyList<ToolSpec>? tools, double? level)
    {
        if (level.HasValue && level is not (>= 0 and <= 0.99)) throw new ArgumentOutOfRangeException(nameof(level));
        return _template.EncodeWithEffort(tokenizer, messages, addGenerationPrompt, enableThinking, tools, enableThinking == false ? 0 : level);
    }
}
