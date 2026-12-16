using System.Text.Json;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>The engine's reading of Nanbeige4.3-3B's <c>tokenizer.json</c> (byte-fallback BPE, Metaspace pre-tokenizer) and chat template against the ids the checkpoint's own tokenizer gives through transformers 5.25.1
/// (tests/python-reference/nanbeige_tokenizer_reference.py, run in the hartsy-ref:cpu container). The expected ids are the <c>ids</c> of Fixtures/Nanbeige/nanbeige_reference.json; the prompts are listed here.
/// Set NANBEIGE_MODEL to the Hugging Face directory's config.json.</summary>
public sealed class NanbeigeTokenizerParityTests
{
    private const string ModelVar = "NANBEIGE_MODEL";
    private const int Bos = 166100;

    private static readonly string[] PlainPrompts =
    [
        "The capital of France is",
        "Write a haiku about autumn rain.",
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
        "南北阁是由BOSS直聘自主研发的大语言模型，请用中文介绍一下你自己。",
        "  leading spaces,  double  spaces and a tab\there; numbers 12345 and 3.14159",
    ];

    private static int[] Expected(JsonElement prompts, string name) => [.. prompts.GetProperty(name).GetProperty("ids").EnumerateArray().Select(static x => x.GetInt32())];

    [RealWeightsFact(ModelVar)]
    [Trait("Category", "Integration")]
    public void PlainPrompts_EncodeToTheIdsOfTheCheckpointsOwnTokenizer()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(ModelVar)!)!;
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nanbeige", "nanbeige_reference.json")));
        JsonElement prompts = reference.RootElement.GetProperty("prompts");
        (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(directory);
        ILlmTokenizer tokenizer = HfChatAssets.LoadTokenizer(directory, [], bos, eos);

        for (int i = 0; i < PlainPrompts.Length; i++)
        {
            // transformers' post-processor puts the begin token in front; the engine's Encode leaves that to the caller.
            int[] actual = [Bos, .. tokenizer.Encode(PlainPrompts[i], addSpecial: true)];
            Assert.Equal(Expected(prompts, $"plain{i}"), actual);
        }
    }

    /// <summary>The tokenizer and chat template the GGUF carries (read from its header; the same in every quantization) give the ids transformers' tokenizer gives for the checkpoint.
    /// NANBEIGE_GGUF is any of the files.</summary>
    [RealWeightsFact("NANBEIGE_GGUF")]
    [Trait("Category", "Integration")]
    public void TheGgufTokenizerAndTemplate_GiveTheIdsOfTheCheckpointsOwnTokenizer()
    {
        using GgufLoader header = new();
        header.Load(Environment.GetEnvironmentVariable("NANBEIGE_GGUF")!);
        ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(header.Metadata);
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nanbeige", "nanbeige_reference.json")));
        JsonElement prompts = reference.RootElement.GetProperty("prompts");
        for (int i = 0; i < PlainPrompts.Length; i++)
        {
            int[] actual = [Bos, .. tokenizer.Encode(PlainPrompts[i], addSpecial: true)];
            Assert.Equal(Expected(prompts, $"plain{i}"), actual);
        }

        string template = header.Metadata.GetString("tokenizer.chat_template") ?? throw new InvalidDataException("The GGUF has no chat template.");
        int[] chat = new JinjaChatTemplate(template, prependBos: true, hfWhitespace: true)
            .Encode(tokenizer, [new ChatMessage("user", "What is 17 times 23? Answer briefly.")], addGenerationPrompt: true);
        Assert.Equal(Expected(prompts, "chat0"), chat);
    }

    [RealWeightsFact(ModelVar)]
    [Trait("Category", "Integration")]
    public void TheChatTemplate_RendersToTheIdsOfTheCheckpointsOwnTemplate()
    {
        string directory = Path.GetDirectoryName(Environment.GetEnvironmentVariable(ModelVar)!)!;
        using JsonDocument reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Nanbeige", "nanbeige_reference.json")));
        (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(directory);
        ILlmTokenizer tokenizer = HfChatAssets.LoadTokenizer(directory, [], bos, eos);
        using JsonDocument config = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "tokenizer_config.json")));
        JinjaChatTemplate template = new(config.RootElement.GetProperty("chat_template").GetString()!, prependBos: true, hfWhitespace: true);

        int[] actual = template.Encode(tokenizer, [new ChatMessage("user", "What is 17 times 23? Answer briefly.")], addGenerationPrompt: true);

        Assert.Equal(Expected(reference.RootElement.GetProperty("prompts"), "chat0"), actual);
    }
}
