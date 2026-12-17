using System.Text;
using System.Text.Json;
using HartsyInference.ModelAssets.Json;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Json;

/// <summary>The <see cref="JsonElement"/> writers against CPython 3.12's <c>json.dumps(json.loads(text), ensure_ascii=False, ...)</c>; every
/// expected string below was printed by CPython.</summary>
public sealed class PythonJsonWriterTests
{
    [Fact]
    public void TheIntegerMinusZero_PrintsAsZero_TheFloatKeepsItsSign()
    {
        using JsonDocument doc = JsonDocument.Parse("""{"x":-0,"y":-0.0,"z":[-0,0,-0e0,-0E5]}""");

        Assert.Equal("""{"x":0,"y":-0.0,"z":[0,0,-0.0,-0.0]}""", PythonJson.Render(doc.RootElement));
    }

    [Fact]
    public void Dumps_IntegerMinusZero_PrintsAsZero()
    {
        using JsonDocument doc = JsonDocument.Parse("""{"x":-0,"y":-0.0}""");

        Assert.Equal("""{"x": 0, "y": -0.0}""", PythonJson.Dumps(doc.RootElement));
    }

    [Fact]
    public void SortedKeys_FollowCodePoints_NotUtf16Units()
    {
        using JsonDocument doc = JsonDocument.Parse("""{"😀":1,"":2,"a":3,"￿":4,"𐀀":5}""");

        Assert.Equal("{\"a\":3,\"\":2,\"￿\":4,\"\U00010000\":5,\"\U0001F600\":1}", PythonJson.Render(doc.RootElement));
    }

    [Fact]
    public void CompareCodePoints_KeepsALoneSurrogateAsItsOwnCodePoint()
    {
        // CPython: '\ud83d' < '' < '\U0001f600'.
        Assert.True(PythonJson.CompareCodePoints("\uD83D", "") < 0);
        Assert.True(PythonJson.CompareCodePoints("", "😀") < 0);
        Assert.True(PythonJson.CompareCodePoints("ab", "abc") < 0);
        Assert.Equal(0, PythonJson.CompareCodePoints("😀", "😀"));
    }

    [Fact]
    public void ARepeatedKey_IsWrittenTwiceInSourceOrder_WhenSorted()
    {
        // System.Text.Json keeps both entries where Python keeps the last value once; the sort is stable, so the render is deterministic.
        using JsonDocument doc = JsonDocument.Parse("""{"b":1,"a":2,"b":3}""");

        Assert.Equal("""{"a":2,"b":1,"b":3}""", PythonJson.Render(doc.RootElement));
    }

    [Fact]
    public void EnsureAscii_EscapesEveryUnitFromDelUp()
    {
        StringBuilder sb = new();

        PythonJson.WriteString(sb, "é\u007f\U0001F600", ensureAscii: true);

        Assert.Equal("\"\\u00e9\\u007f\\ud83d\\ude00\"", sb.ToString());
    }
}
