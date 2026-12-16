using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using Xunit;
using static HartsyInference.LLM.Tests.Ssm.SenseNovaLoopGgufTests;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The value-head untile of a matrix the file stores unquantized (BF16, as the Haru-122B trunk does for every dense weight,
/// <c>ssm_out</c> included) only moves bytes. Whether a caller keeps whole quantized blocks therefore cannot change what such a
/// model runs: the type stays and the values are the file's, exactly.</summary>
public sealed class Qwen35UntileUnquantizedTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Untile_ABf16MatrixKeepsItsTypeAndItsBytes(bool keepWholeBlocks)
    {
        // Shaped like the 122B's ssm_out: sixteen key heads, four value heads per key head, 128 columns a head (scaled down).
        const int keyHeads = 4, repeat = 4, headCols = 16, rows = 5, cols = keyHeads * repeat * headCols;
        float[] grouped = SenseNovaLoopTests.Gaussian(new Random(11), rows * cols, 1f);
        float[] tiled = TileColumns(grouped, rows, headCols, keyHeads, repeat);
        using Tensor tiledF32 = Matrix(tiled, rows, cols);
        using Tensor tiledBf16 = tiledF32.CastTo(DType.BF16);
        using Tensor tiledBack = tiledBf16.CastTo(DType.F32);
        float[] expected = TileColumns(tiledBack.AsReadOnlySpan<float>().ToArray(), rows, headCols, keyHeads, repeat, inverse: true);

        List<Tensor> owned = [];
        Tensor untiled = Qwen35Model.UntileColumns(tiledBf16, keyHeads, repeat, headCols, owned, keepWholeBlocks);

        Assert.Equal(DType.BF16, untiled.DType);
        using Tensor untiledF32 = untiled.CastTo(DType.F32);
        Assert.Equal(expected, untiledF32.AsReadOnlySpan<float>().ToArray());
        foreach (Tensor t in owned) t.Dispose();
    }
}
