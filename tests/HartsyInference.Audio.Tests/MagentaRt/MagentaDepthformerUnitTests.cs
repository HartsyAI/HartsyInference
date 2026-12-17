using System.Text.Json;
using HartsyInference.Audio.Models.MagentaRt;
using Xunit;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>The base configuration's id arithmetic and its tensor list against the real checkpoint's header.</summary>
public sealed class MagentaDepthformerUnitTests
{
    private static readonly MagentaDepthformerConfig Base = MagentaDepthformerConfig.Base;

    [Fact]
    public void MaskedInputAudioReadsRowSixOfEachChannelsBlock()
    {
        int[] rows = Enumerable.Range(0, Base.AudioInputLevels).Select(c => Base.RegularRow(c, Base.DataInputId(-1))).ToArray();
        Assert.Equal([6, 1037, 2068, 3099, 4130, 5161, 6192, 7223], rows);
    }

    [Fact]
    public void SilentInputAudioReadsTheSilentCodePlusSevenOfEachChannelsBlock()
    {
        int[] rows = Enumerable.Range(0, Base.AudioInputLevels)
            .Select(c => Base.RegularRow(c, Base.DataInputId(MagentaDepthformerConfig.SilentCodes[c]))).ToArray();
        Assert.Equal([688, 1924, 2473, 3557, 5122, 5281, 7216, 7259], rows);
    }

    [Fact]
    public void TheRegularTableHasEveryChannelsIdsRoundedTo128()
    {
        Assert.Equal(8353, Base.RegularVocab.Sum());
        Assert.Equal(8448, Base.RegularRows);
        Assert.Equal(8248, Base.RegularRow(8, 0));
        Assert.Equal(8321, Base.RegularRow(11, 0));
        Assert.Equal(24, Base.InputChannels);
        Assert.Equal(12294, Base.OutputVocab);
        Assert.Equal(6 + (11 * 1024), Base.CodebookStart(11));
    }

    [Fact]
    public void TheKeyMapCoversEveryDepthformerTensorOfTheRealHeaderWithItsShape()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Magenta", "depthformer_header.json");
        using JsonDocument header = JsonDocument.Parse(File.ReadAllText(path));
        Dictionary<string, long[]> stored = header.RootElement.GetProperty("tensors").EnumerateObject()
            .ToDictionary(p => p.Name, p => p.Value.EnumerateArray().Select(v => v.GetInt64()).ToArray());
        IReadOnlyDictionary<string, long[]> expected = MagentaDepthformerCheckpoint.ExpectedShapes(Base);

        Assert.Equal(413, stored.Count);
        Assert.Equal(stored.Keys.Order(StringComparer.Ordinal), expected.Keys.Order(StringComparer.Ordinal));
        foreach ((string name, long[] shape) in stored)
            Assert.True(shape.SequenceEqual(expected[name]), $"{name}: [{string.Join(", ", shape)}] against [{string.Join(", ", expected[name])}]");
    }

    [Fact]
    public void OutOfRangeIdsAreRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => Base.RegularRow(0, 1031));
        Assert.Throws<ArgumentOutOfRangeException>(() => Base.RegularRow(12, 0));
    }
}
