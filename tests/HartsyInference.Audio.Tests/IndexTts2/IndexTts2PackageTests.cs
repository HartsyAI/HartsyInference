using HartsyInference.Audio.Models.IndexTts2;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Audio.Tests.IndexTts2;

public sealed class IndexTts2PackageTests
{
    [Theory]
    [InlineData("generator.")]
    [InlineData("")]
    public void BigVganUsesTheCheckpointNamespace(string prefix)
    {
        Dictionary<string, Tensor> weights = new() { [prefix + "conv_pre.bias"] = null! };
        Assert.Equal(prefix, IndexTts2BigVganGenerator.WeightPrefix(weights));
    }

    [Fact]
    public void ClassifierUsesItsTwoMessageFormatUnlessThePackageSuppliesOne()
    {
        string dir = Directory.CreateTempSubdirectory().FullName;
        try
        {
            TextTokenizer tokenizer = new();
            ChatMessage[] messages = [new("system", "文本情感分类"), new("user", "Calm {{ voice }}")];
            string Render() => tokenizer.Decode(IndexTts2QwenEmotion.Template(dir).Encode(tokenizer, messages, true, false));
            Assert.Equal("System: 文本情感分类<|endoftext|>\nHuman: Calm {{ voice }}<|endoftext|>\nAssistant:", Render());
            File.WriteAllText(Path.Combine(dir, "chat_template.jinja"), "Local {{ messages[1].content }}");
            Assert.Equal("Local Calm {{ voice }}", Render());
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private sealed class TextTokenizer : ILlmTokenizer
    {
        public int[] Encode(string text, bool addSpecial) => EncodeOrdinary(text);
        public int[] EncodeOrdinary(string text) => [.. text.Select(c => (int)c)];
        public string Decode(IReadOnlyList<int> ids) => new([.. ids.Select(i => (char)i)]);
        public int? SpecialId(string token) => null;
        public int? BosId => null;
        public int? EosId => null;
        public IReadOnlyList<int> StopIds => [];
        public string? BosToken => null;
        public string? EosToken => null;
    }
}
