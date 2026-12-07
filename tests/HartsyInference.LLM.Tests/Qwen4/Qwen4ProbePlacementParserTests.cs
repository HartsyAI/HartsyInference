using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The <c>QWEN4_PLACEMENT</c> parser on the CPU lane: the probe class is <c>Category=GpuIntegration</c>, so tests inside it
/// never run there.</summary>
public sealed class Qwen4ProbePlacementParserTests
{
    [Fact]
    public void ParsePlacement_ReadsTheLabLayout()
    {
        (int Ordinal, int Start, int End)[]? stages = Qwen4GgufCudaProbeTests.ParsePlacement("cuda:0=0-26,cuda:1=26-40");
        Assert.NotNull(stages);
        Assert.Equal(new[] { (0, 0, 26), (1, 26, 40) }, stages);
    }

    [Theory]
    [InlineData("cuda:x=0-40")]
    [InlineData("cuda:0=0-26,cuda:1=27-40")]
    [InlineData("cuda:-1=0-40")]
    [InlineData("cuda:0=5-3")]
    [InlineData("cuda:0=0-0")]
    [InlineData(",")]
    [InlineData("vulkan:0=0-40")]
    public void ParsePlacement_RefusesMalformedStages(string raw) =>
        Assert.Throws<InvalidOperationException>(() => Qwen4GgufCudaProbeTests.ParsePlacement(raw));
}
