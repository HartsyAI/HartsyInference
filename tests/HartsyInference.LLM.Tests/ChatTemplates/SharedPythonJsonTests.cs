using HartsyInference.LLM.ChatTemplates;
using Xunit;

namespace HartsyInference.LLM.Tests.ChatTemplates;

/// <summary>The chat-template JSON writers (<see cref="PyJson"/> and the <c>tojson</c> filter) print floats and strings through
/// <c>HartsyInference.ModelAssets.Json.PythonJson</c>; expected strings are CPython 3.12's <c>json.dumps(json.loads(Text))</c>, including
/// 2^-25, which the "R"-based printers these replaced wrote with 16 digits that do not read back.</summary>
public sealed class SharedPythonJsonTests
{
    private const string Text = "{\"a\":0.1,\"b\":2.9802322387695312e-08,\"c\":\"é\\n\\u0001\",\"d\":[1e16,-0.0,-0]}";

    [Fact]
    public void PyJson_DumpsLikeCPython()
    {
        Assert.Equal("{\"a\": 0.1, \"b\": 2.9802322387695312e-08, \"c\": \"é\\n\\u0001\", \"d\": [1e+16, -0.0, 0]}", PyJson.Dump(PyJson.Parse(Text)));
    }

    [Fact]
    public void ToJsonFilter_WithEnsureAscii_DumpsLikeCPython()
    {
        string json = Values.ToJson(Values.ParseJson(Text), new JsonStyle(true, ", ", ": ", false));

        Assert.Equal("{\"a\": 0.1, \"b\": 2.9802322387695312e-08, \"c\": \"\\u00e9\\n\\u0001\", \"d\": [1e+16, -0.0, 0]}", json);
    }

    [Fact]
    public void PyFloat_PrintsLikePythonStr()
    {
        Assert.Equal("2.9802322387695312e-08", Values.PyFloat(Math.Pow(2, -25)));
        Assert.Equal("nan", Values.PyFloat(double.NaN));
        Assert.Equal("-inf", Values.PyFloat(double.NegativeInfinity));
        Assert.Equal("-0.0", Values.PyFloat(-0.0));
    }
}
