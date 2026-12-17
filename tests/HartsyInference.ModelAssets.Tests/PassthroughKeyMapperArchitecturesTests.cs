using HartsyInference.ModelAssets.Gguf.KeyMappers;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>The passthrough mapper claims exactly the architectures it claimed on <c>main</c>, plus <c>clef2</c>: no other file is routed differently.</summary>
public sealed class PassthroughKeyMapperArchitecturesTests
{
    [Fact]
    public void Architectures_AreTheOnesMainClaimed_PlusClef2()
    {
        string[] onMain = ["passthrough", "bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "neo-bert", "mamba", "mamba2", "rwkv6", "rwkv7", "t5", "t5encoder", "qwen35", "qwen35moe", "sensenova_loop", "qwen4exp", "clip"];

        Assert.Equal(onMain.Order(StringComparer.Ordinal), new PassthroughKeyMapper().Architectures.Where(static a => a != "clef2").Order(StringComparer.Ordinal));
        Assert.Contains("clef2", new PassthroughKeyMapper().Architectures);
    }
}
