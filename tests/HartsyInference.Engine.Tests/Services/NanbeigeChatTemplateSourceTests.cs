using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Which chat template a Nanbeige directory uses: transformers 5.25.1 reads <c>tokenizer_config.json</c> first and then lets a <c>chat_template.jinja</c> beside it replace the template it found.</summary>
public sealed class NanbeigeChatTemplateSourceTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-nanbeige-template-" + Guid.NewGuid().ToString("N"));

    public NanbeigeChatTemplateSourceTests() => Directory.CreateDirectory(_root);

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private void Config(string template) => File.WriteAllText(Path.Combine(_root, "tokenizer_config.json"), "{\"chat_template\":\"" + template + "\"}");

    [Fact]
    public void AJinjaFileBesideTheConfig_ReplacesTheTemplateInTheConfig()
    {
        Config("from the config");
        File.WriteAllText(Path.Combine(_root, "chat_template.jinja"), "from the file");

        Assert.Equal("from the file", HfTextDirectoryLoader.NanbeigeChatTemplate(_root));
    }

    [Fact]
    public void WithoutAJinjaFile_TheConfigTemplateIsUsed()
    {
        Config("from the config");

        Assert.Equal("from the config", HfTextDirectoryLoader.NanbeigeChatTemplate(_root));
    }

    [Fact]
    public void AJinjaFileAlone_IsEnough()
    {
        File.WriteAllText(Path.Combine(_root, "chat_template.jinja"), "from the file");

        Assert.Equal("from the file", HfTextDirectoryLoader.NanbeigeChatTemplate(_root));
    }

    [Fact]
    public void WithNeither_ThereIsNoTemplate()
    {
        Assert.Null(HfTextDirectoryLoader.NanbeigeChatTemplate(_root));
    }
}
