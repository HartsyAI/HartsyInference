using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.Ergo;

/// <summary>The tokenizer and chat template of an Ergo directory, built from its own files: <c>tokenizer.json</c> through the shared SentencePiece-style BPE core, <c>chat_template.jinja</c> rendered with
/// transformers' whitespace rules, and the reply markers (reasoning, tool calls, stops) from <c>tokenizer_config.json</c>.</summary>
public static class ErgoTextAssets
{
    /// <summary>Loads the directory's tokenizer and template.</summary>
    /// <exception cref="HartsyInferenceException">A file is missing, or the tokenizer config names a marker the tokenizer does not have as a control token.</exception>
    public static (ILlmTokenizer Tokenizer, IChatTemplate Template) Load(string directory)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        string configPath = Path.Combine(directory, "tokenizer_config.json");
        string templatePath = Path.Combine(directory, "chat_template.jinja");
        foreach (string required in new[] { configPath, templatePath, Path.Combine(directory, "tokenizer.json") })
            if (!File.Exists(required)) throw new HartsyInferenceException($"'{directory}' has no {Path.GetFileName(required)}, which the Ergo Text path needs.");
        ControlTokenMarkers markers = ControlTokenMarkers.FromTokenizerConfig(File.ReadAllText(configPath))
            ?? throw new HartsyInferenceException($"'{configPath}' has no response_template; the Ergo Text path parses replies by its markers.");
        SentencePieceBpeTokenizer tokenizer;
        try
        {
            // The chat prompt carries no BOS; the end token closes every turn, and the markers' stops (the turn end and <eos>) end generation.
            tokenizer = SentencePieceBpeTokenizer.FromFile(Path.Combine(directory, "tokenizer.json"),
                new SentencePieceBpeOptions { EosToken = markers.Stops[0], StopTokens = markers.Stops });
        }
        catch (InvalidOperationException ex)
        {
            throw new HartsyInferenceException($"The Ergo tokenizer.json in '{directory}' does not have a token its config names: {ex.Message}", ex);
        }
        if (!ControlTokenOutputParser.Handles(markers, tokenizer))
            throw new HartsyInferenceException($"The Ergo tokenizer.json in '{directory}' lacks a control token the response_template names.");
        return (tokenizer, new JinjaChatTemplate(File.ReadAllText(templatePath), hfWhitespace: true, responseMarkers: markers));
    }
}
