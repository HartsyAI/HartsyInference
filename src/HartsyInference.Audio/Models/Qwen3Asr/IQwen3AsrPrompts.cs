namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>The token side of <see cref="Qwen3AsrRecognizer"/>: the two prompts, the stop ids and decoding.
/// <see cref="Qwen3AsrTokenizer"/> is the real one; tests give tiny models small ids.</summary>
internal interface IQwen3AsrPrompts
{
    /// <summary>Ids that end the recogniser's decoding.</summary>
    int[] StopIds { get; }

    /// <summary>The recogniser prompt for <paramref name="audioTokens"/> audio rows.</summary>
    int[] RecognizerPrompt(int audioTokens, string? context, string? forcedLanguage);

    /// <summary>The aligner input for <paramref name="audioTokens"/> audio rows and <paramref name="words"/>.</summary>
    int[] AlignerPrompt(int audioTokens, IReadOnlyList<string> words);

    /// <summary>The text of generated ids, special tokens dropped.</summary>
    string Decode(IReadOnlyList<int> ids);
}
