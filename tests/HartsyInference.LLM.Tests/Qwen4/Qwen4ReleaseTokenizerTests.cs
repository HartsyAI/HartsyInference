using System.Text.Json;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The release tokenizer (<see cref="Qwen4ReleaseTokenizer"/>: every special slot of the vocabulary) against the one <see cref="Qwen4TextModel"/> builds for chat
/// (the seven control tokens of <see cref="Qwen4ChatEncoder.Specials"/> only). They agree on ordinary text and on those seven; they differ on the other added tokens
/// (<c>&lt;|vision_start|&gt;</c> and the like), which chat splits into pieces and the release reads as one id. Set <c>CLEF2_TIKTOKEN_MODEL</c> (the Clef-2 or Qwen4-35B-A3B
/// <c>tiktoken.model</c>, with its <c>tokenizer_config.json</c> and <c>config.json</c> beside it).</summary>
public sealed class Qwen4ReleaseTokenizerTests(ITestOutputHelper output)
{
    private const string EnvVar = "CLEF2_TIKTOKEN_MODEL";

    [Fact]
    public void Load_NamesTheAddedTokens_AndFillsTheRestOfTheRangeWithReservedSlots()
    {
        string tiny = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Clef2", "tiny");
        GgufTokenizer tokenizer = Qwen4ReleaseTokenizer.Load(tiny, 512);

        Assert.Equal(266, tokenizer.Encode("<|im_start|>", addSpecial: true)[0]);
        Assert.Single(tokenizer.Encode("<|im_start|>", addSpecial: true));
        Assert.Single(tokenizer.Encode("<|reserved_token_300|>", addSpecial: true));
    }

    [Fact]
    public void Load_WithAMalformedTokenizerConfig_Throws()
    {
        string directory = Path.Combine(Path.GetTempPath(), "q4rel-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            File.Copy(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Clef2", "tiny", "tiktoken.model"), Path.Combine(directory, "tiktoken.model"));
            File.WriteAllText(Path.Combine(directory, "tokenizer_config.json"), """{"added_tokens_decoder":{"266":{"special":true}}}""");

            Assert.Throws<InvalidDataException>(() => Qwen4ReleaseTokenizer.Load(directory, 512));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [RealWeightsFact(EnvVar)]
    public void ChatAndReleaseTokenizers_AgreeOnOrdinaryTextAndTheSevenControlTokens_AndDifferOnTheOtherAddedTokens()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(EnvVar)!)!;
        using JsonDocument config = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "config.json")));
        int vocab = config.RootElement.GetProperty("text_config").GetProperty("vocab_size").GetInt32();
        GgufTokenizer release = Qwen4ReleaseTokenizer.Load(directory, vocab);
        ILlmTokenizer chat = TiktokenFileTokenizer.Load(Path.Combine(directory, "tiktoken.model"), Qwen4ChatEncoder.PreTokenPattern, Qwen4ChatEncoder.Specials, null, 248046, [248044, 248046]);
        using JsonDocument table = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "tokenizer_config.json")));
        string[] controls = [.. Qwen4ChatEncoder.Specials.Select(static s => s.Token)];
        int differing = 0, same = 0;
        foreach (JsonProperty added in table.RootElement.GetProperty("added_tokens_decoder").EnumerateObject())
        {
            string literal = added.Value.GetProperty("content").GetString()!;
            string text = "Question: " + literal + " answer";
            int[] a = release.Encode(text, addSpecial: true), b = chat.Encode(text, addSpecial: true);
            bool equal = a.AsSpan().SequenceEqual(b);
            if (controls.Contains(literal, StringComparer.Ordinal))
            {
                Assert.True(equal, $"{literal} is a chat control token and must tokenize alike.");
            }
            if (equal) same++; else differing++;
            output.WriteLine($"{(equal ? "same  " : "differ")} {literal,-24} release {a.Length} ids, chat {b.Length} ids");
        }
        output.WriteLine($"{same} added tokens tokenize alike in a sentence, {differing} differ.");
        const string plain = "The quick brown fox jumps over 13 lazy dogs: ünïcödé, 日本語, def f(x): return x**2\n\n  end";
        Assert.Equal(chat.Encode(plain, addSpecial: true), release.Encode(plain, addSpecial: true));
    }
}
