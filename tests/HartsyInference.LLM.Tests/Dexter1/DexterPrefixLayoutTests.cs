using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The prefix of a tiny step laid out by hand: a 2-token prompt, a 2x2 frame, a 1x2 crop, six history rows with one time marker,
/// four head tokens.</summary>
public sealed class DexterPrefixLayoutTests
{
    private const int Start = 100, End = 101;

    internal static readonly DexterConfig Tiny = new()
    {
        ChunkSize = 4, HistoryRows = 6, ActionOffset = 2, PointerHiddenSize = 2, StatusTokenCount = 2, SharedActionTokenCount = 2,
        PixelMeanX = 650f, PixelMeanY = 382f, PixelScalePx = 300f,
    };

    private static DexterLayoutInputs Inputs(double[]? times = null, float[]? cursors = null) => new()
    {
        PromptIds = [10, 11],
        RowTimes = times ?? [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        CursorUnitXy = cursors ?? [0.1f, 0.1f, 0.9f, 0.1f, 0.1f, 0.9f, 0.9f, 0.9f, 0.5f, 0.5f, 1f, 0f],
        FrameRows = 2, FrameCols = 2, FoveaRows = 1, FoveaCols = 2, FoveaBox = [0.5f, 0f, 0.5f, 0.5f],
    };

    /// <summary>The layout of the default inputs, for the tests of the heads that read it.</summary>
    internal static DexterPrefixLayout DefaultLayout() => Build(Inputs()).Layout;

    private static (DexterPrefixLayout Layout, List<string> Markers) Build(DexterLayoutInputs inputs)
    {
        List<string> markers = [];
        DexterPrefixLayoutBuilder builder = new(Tiny, Start, End, text =>
        {
            markers.Add(text);
            return [200, 201];
        });
        return (builder.Build(inputs), markers);
    }

    private static (int T, int H, int W) At(DexterPrefixLayout layout, int slot) =>
        (layout.Positions[slot], layout.Positions[layout.Length + slot], layout.Positions[(2 * layout.Length) + slot]);

    [Fact]
    public void TheSlotsComeInPromptFrameCropHistoryHeadOrder()
    {
        (DexterPrefixLayout layout, _) = Build(Inputs());

        Assert.Equal(24, layout.Length);
        Assert.Equal(2, layout.PromptLength);
        Assert.Equal([10, 11, Start, End, Start, End, 200, 201], layout.TextIds);
        Assert.Equal(4, layout.Segments.Count(s => s == DexterSegment.Frame));
        Assert.Equal(2, layout.Segments.Count(s => s == DexterSegment.Fovea));
        Assert.Equal(6, layout.Segments.Count(s => s == DexterSegment.State));
        Assert.Equal(4, layout.Segments.Count(s => s == DexterSegment.Head));
        Assert.Equal([DexterSegment.Text, DexterSegment.Text, DexterSegment.Text], layout.Segments[..3]);
        Assert.Equal(Enumerable.Repeat(DexterSegment.Head, 4), layout.Segments[20..]);
        Assert.Equal(Enumerable.Range(0, 6),
            Enumerable.Range(12, 8).Where(s => layout.Segments[s] == DexterSegment.State).Select(s => layout.Indices[s]));
    }

    [Fact]
    public void TextAndHeadTokensTakeOneSequentialPositionOnAllThreeAxes()
    {
        (DexterPrefixLayout layout, _) = Build(Inputs());

        Assert.Equal((0, 0, 0), At(layout, 0));
        Assert.Equal((1, 1, 1), At(layout, 1));
        Assert.Equal((2, 2, 2), At(layout, 2));
        Assert.Equal((5, 5, 5), At(layout, 7));
        Assert.Equal((6, 6, 6), At(layout, 8));
        Assert.Equal((9, 9, 9), At(layout, 11));
        Assert.Equal((10, 10, 10), At(layout, 15));
        Assert.Equal((11, 11, 11), At(layout, 16));
        Assert.Equal([(12, 12, 12), (13, 13, 13), (14, 14, 14), (15, 15, 15)], Enumerable.Range(20, 4).Select(s => At(layout, s)));
    }

    [Fact]
    public void TheFramePatchesTakeTimeAtTheStartAndRowAndColumnOffsetsAndTheImageAdvancesByItsLongerSide()
    {
        (DexterPrefixLayout layout, _) = Build(Inputs());

        Assert.Equal([(3, 3, 3), (3, 3, 4), (3, 4, 3), (3, 4, 4)], Enumerable.Range(3, 4).Select(s => At(layout, s)));
        // The next text slot, the closing marker, sits two positions on: max(rows, cols) of the frame.
        Assert.Equal(5, At(layout, 7).T);
    }

    [Fact]
    public void TheCropSitsAtTheFramePatchUnderEachOfItsPatchCentres()
    {
        (DexterPrefixLayout layout, _) = Build(Inputs());

        // Centres (0.625, 0.25) and (0.875, 0.25) both lie in frame patch row 0, column 1; the crop adds two positions (its longer side) afterwards.
        Assert.Equal([(3, 3, 4), (3, 3, 4)], new[] { At(layout, 9), At(layout, 10) });
        Assert.Equal(9, At(layout, 11).T);
    }

    [Fact]
    public void EveryHistoryRowSitsAtTheFramePatchUnderItsCursorAndTakesNoPositionOfItsOwn()
    {
        (DexterPrefixLayout layout, _) = Build(Inputs());

        // Rows 0..5 are slots 12, 13, 14, 17 (after the marker at 15 and 16), 18, 19.
        int[] slots = [12, 13, 14, 17, 18, 19];
        (int, int, int)[] expected = [(3, 3, 3), (3, 3, 4), (3, 4, 3), (3, 4, 4), (3, 4, 4), (3, 3, 4)];
        Assert.Equal(expected, slots.Select(s => At(layout, s)));
        Assert.All(slots, s => Assert.Equal(DexterSegment.State, layout.Segments[s]));
    }

    [Fact]
    public void ATimeMarkerPrecedesTheRowsThatLieActionOffsetPlusAChunkBeforeTheNewest()
    {
        (_, List<string> markers) = Build(Inputs());

        // Of six rows only the one two before the newest has (2 - 2) % 4 == 0 and is not the newest: row 3, 0.3 s after the first.
        Assert.Equal(["<0.30 seconds>"], markers);
    }

    [Theory]
    [InlineData(0, false)]
    [InlineData(1, false)]
    [InlineData(2, true)]
    [InlineData(3, false)]
    [InlineData(5, false)]
    [InlineData(6, true)]
    [InlineData(10, true)]
    public void AMarkerPrecedesARowOnlyWhenItIsAboveTheNewestAndOnTheChunkGrid(int rowsBeforeNewest, bool expected)
    {
        DexterPrefixLayoutBuilder builder = new(Tiny, Start, End, _ => [1]);

        Assert.Equal(expected, builder.HasMarker(rowsBeforeNewest));
    }

    [Fact]
    public void TheFramePatchesAndCropPatchesCarryTheirCentresAndSizes()
    {
        (DexterPrefixLayout layout, _) = Build(Inputs());

        Assert.Equal([0.25f, 0.25f], layout.ImageCentres[6..8].Select(v => MathF.Round(v, 5)));
        Assert.Equal([0.5f, 0.5f], layout.ImageSizes[6..8]);
        Assert.Equal([0.75f, 0.75f], layout.ImageCentres[12..14].Select(v => MathF.Round(v, 5)));
        Assert.Equal([0.625f, 0.25f], layout.ImageCentres[18..20].Select(v => MathF.Round(v, 5)));
        Assert.Equal([0.25f, 0.5f], layout.ImageSizes[18..20].Select(v => MathF.Round(v, 5)));
        Assert.Equal([0f, 0f], layout.ImageCentres[0..2]);
        Assert.False(layout.IsPatch(0));
        Assert.True(layout.IsPatch(3));
        Assert.True(layout.IsPatch(10));
        Assert.False(layout.IsPatch(12));
    }

    [Fact]
    public void AnEmptyEncodingOfAMarkerIsRefusedAndTheEncoderIsAskedForEveryMarker()
    {
        int calls = 0;
        DexterPrefixLayoutBuilder builder = new(Tiny, Start, End, _ =>
        {
            calls++;
            return [1];
        });
        DexterLayoutInputs inputs = Inputs();
        builder.Build(inputs);
        builder.Build(inputs);
        Assert.Equal(2, calls);

        DexterPrefixLayoutBuilder empty = new(Tiny, Start, End, _ => []);
        Assert.Throws<InvalidDataException>(() => empty.Build(inputs));
    }

    [Fact]
    public void InputsThatDoNotFitTheConfigAreRefused()
    {
        DexterPrefixLayoutBuilder builder = new(Tiny, Start, End, _ => [1]);

        Assert.Throws<ArgumentException>(() => builder.Build(Inputs(times: [0.0, 0.1])));
        Assert.Throws<ArgumentException>(() => builder.Build(Inputs(cursors: [0.1f, 0.1f])));
        Assert.Throws<ArgumentException>(() => builder.Build(Inputs() with { PromptIds = [] }));
        Assert.Throws<ArgumentException>(() => builder.Build(Inputs() with { FrameRows = 0 }));
        Assert.Throws<ArgumentException>(() => builder.Build(Inputs() with { FoveaBox = [0f, 0f, 1f] }));
    }

    [Fact]
    public void ATimeCursorOrBoxThatIsNotFiniteIsRefusedBeforeItReachesAnIntegerCast()
    {
        DexterPrefixLayoutBuilder builder = new(Tiny, Start, End, _ => [1]);

        Assert.Throws<ArgumentException>(() => builder.Build(Inputs(times: [0.0, 0.1, 0.2, 0.3, 0.4, double.NaN])));
        Assert.Throws<ArgumentException>(() => builder.Build(Inputs(times: [0.0, 0.1, 0.2, 0.3, 0.4, double.PositiveInfinity])));
        float[] nanCursor = [0.1f, 0.1f, 0.9f, 0.1f, 0.1f, 0.9f, 0.9f, 0.9f, 0.5f, 0.5f, float.NaN, 0f];
        Assert.Throws<ArgumentException>(() => builder.Build(Inputs(cursors: nanCursor)));
        Assert.Throws<ArgumentException>(() => builder.Build(Inputs() with { FoveaBox = [0f, float.NaN, 0.5f, 0.5f] }));
    }
}
