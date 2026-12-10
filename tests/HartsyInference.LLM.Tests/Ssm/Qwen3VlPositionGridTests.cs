using HartsyInference.LLM.Multimodal;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The learned position table of a Qwen3-VL mmproj is <c>[hidden, side²]</c> as the GGUF labels it, so the grid side comes from the
/// row count (elements over width), not the first dimension: the Qwen4 and Qwen3.5 towers hold 2304 rows, a 48x48 grid, at widths 1152 and
/// 768, which the first dimension would read as 34 and 28.</summary>
public sealed class Qwen3VlPositionGridTests
{
    [Theory]
    [InlineData(1152)]
    [InlineData(768)]
    public void RealTables_GiveTheFortyEightGrid(int hidden)
    {
        Assert.Equal(48, Qwen3VlEncoder.PositionGrid(2304L * hidden, hidden));
    }

    [Fact]
    public void ANonSquareRowCount_IsRefused()
    {
        Assert.Throws<InvalidDataException>(() => Qwen3VlEncoder.PositionGrid(2300L * 32, 32));
    }
}
