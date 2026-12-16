using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Where the token embedding lives is decided at load from the backend's own gather check, so a backend without the row gather
/// keeps the table on the host instead of failing at the first decode step.</summary>
public sealed class Qwen4EmbedPlacementTests
{
    [Theory]
    [InlineData(2048)]
    [InlineData(2047)]
    public void BackendWithoutTheGather_KeepsTheTableOnTheHost(int width)
    {
        using IBackend cpu = new CpuBackend();

        string? reason = Qwen4Model.HostEmbedReason(cpu, DType.Q8_0, width, expertsOffloaded: false, stageBytes: 0, tableBytes: 1, budget: long.MaxValue);

        Assert.False(cpu.CanGatherEmbedRow(DType.Q8_0, width));
        Assert.NotNull(reason);
        Assert.Contains("no row gather", reason);
    }

    [Fact]
    public void ExpertOffload_KeepsTheTableOnTheHost_BeforeTheGatherIsAsked()
    {
        using IBackend cpu = new CpuBackend();

        Assert.Equal("the stage keeps an expert offload",
            Qwen4Model.HostEmbedReason(cpu, DType.F32, 2048, expertsOffloaded: true, stageBytes: 0, tableBytes: 1, budget: long.MaxValue));
    }
}
