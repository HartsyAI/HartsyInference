using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.LLM.Tests.Ling33Flash;

/// <summary>Prompt IDs from the pinned Python tokenizers release and Jinja rendering.</summary>
public sealed class TokenizerTests
{
    [Trait("Category", "Integration")]
    [RealWeightsFact("LING33_TOKENIZER", "LING33_CHAT_TEMPLATE")]
    public void OfficialPromptMatchesPythonForBothThinkingModes()
    {
        string path = Path.GetDirectoryName(Environment.GetEnvironmentVariable("LING33_TOKENIZER"))!;
        (ILlmTokenizer tokenizer, IChatTemplate template) = HfChatAssets.Load(path, [156892, 156895],
            "<|startoftext|>", "<|role_end|>", hfWhitespace: true);
        Assert.Equal([678, 7706, 300, 11406, 341], tokenizer.EncodeOrdinary("The capital of France is"));
        Assert.Equal([11719, 18878, 220, 17, 15, 17, 21, 0], tokenizer.EncodeOrdinary("中文 e\u0301 2026!"));
        ChatMessage[] messages = [ChatMessage.User("Hello")];
        Assert.Equal([157151, 90827, 157152, 14136, 5381, 6350, 928, 156895, 157151, 39, 116171, 157152, 14455, 156895,
            157151, 8469, 7342, 5468, 157152, 198, 156903, 156904], template.Encode(tokenizer, messages, true, false));
        Assert.Equal([157151, 90827, 157152, 14136, 5381, 6350, 366, 156895, 157151, 39, 116171, 157152, 14455, 156895,
            157151, 8469, 7342, 5468, 157152, 198, 156903], template.Encode(tokenizer, messages, true, true));
    }
}
