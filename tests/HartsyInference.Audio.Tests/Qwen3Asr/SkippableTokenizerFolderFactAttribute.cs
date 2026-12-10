using Xunit;

namespace HartsyInference.Audio.Tests.Qwen3Asr;

/// <summary>Skips unless <see cref="Variable"/> names a folder holding <c>vocab.json</c>, <c>merges.txt</c> and
/// <c>tokenizer_config.json</c>.</summary>
public sealed class SkippableTokenizerFolderFactAttribute : FactAttribute
{
    /// <summary>The environment variable naming the folder.</summary>
    public const string Variable = "HARTSY_QWEN3_ASR_TOKENIZER_DIR";

    public SkippableTokenizerFolderFactAttribute()
    {
        string? folder = Environment.GetEnvironmentVariable(Variable);
        if (string.IsNullOrWhiteSpace(folder) || !File.Exists(Path.Combine(folder, "vocab.json"))
            || !File.Exists(Path.Combine(folder, "merges.txt")) || !File.Exists(Path.Combine(folder, "tokenizer_config.json")))
        {
            Skip = $"SKIPPED: {Variable} does not name a folder with the Qwen3-ASR tokenizer files.";
        }
    }
}
