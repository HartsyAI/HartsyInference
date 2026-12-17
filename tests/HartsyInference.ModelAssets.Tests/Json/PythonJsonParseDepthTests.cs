using System.Text;
using HartsyInference.ModelAssets.Json;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Json;

/// <summary><see cref="PythonJson.TryParse"/> reads user prompts (Fibo 2.0 captions) and recurses per level, so nesting is capped at
/// <see cref="PythonJson.MaxDepth"/> arrays and objects together: 256 levels parse, 257 come back false instead of overflowing the stack.</summary>
public sealed class PythonJsonParseDepthTests
{
    [Fact]
    public void TheCap_Is256()
    {
        Assert.Equal(256, PythonJson.MaxDepth);
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(255, true)]
    [InlineData(256, true)]
    [InlineData(257, false)]
    public void NestedArrays_ParseUpToTheCap(int depth, bool parses)
    {
        string text = new string('[', depth) + new string(']', depth);

        Assert.Equal(parses, PythonJson.TryParse(text, out object? value));
        if (parses)
        {
            Assert.Equal(text, PythonJson.Dumps(value));
        }
    }

    [Theory]
    [InlineData(255, true)]
    [InlineData(256, true)]
    [InlineData(257, false)]
    public void NestedObjects_ParseUpToTheCap(int depth, bool parses)
    {
        string text = Objects(depth);

        Assert.Equal(parses, PythonJson.TryParse(text, out object? value));
        if (parses)
        {
            Assert.Equal(text, PythonJson.Dumps(value));
        }
    }

    [Theory]
    [InlineData(256, true)]
    [InlineData(257, false)]
    public void ArraysAndObjectsCountTogether(int depth, bool parses)
    {
        // Arrays and objects alternate; the innermost container is empty, so the text nests exactly depth containers.
        StringBuilder text = new(), close = new();
        for (int i = 0; i < depth - 1; i++)
        {
            text.Append(i % 2 == 0 ? "[" : "{\"k\":");
            close.Insert(0, i % 2 == 0 ? "]" : "}");
        }
        text.Append((depth - 1) % 2 == 0 ? "[]" : "{}").Append(close);

        Assert.Equal(parses, PythonJson.TryParse(text.ToString(), out object? value));
        if (parses)
        {
            Assert.Equal(text.ToString(), PythonJson.Dumps(value));
        }
    }

    [Fact]
    public void AHundredThousandOpenBrackets_AreReadAsPlainText()
    {
        Assert.False(PythonJson.TryParse(new string('[', 100_000), out _));
        Assert.False(PythonJson.TryParse(new string('[', 100_000) + new string(']', 100_000), out _));
        Assert.False(PythonJson.TryParse(string.Concat(Enumerable.Repeat("{\"a\":", 100_000)), out _));
    }

    private static string Objects(int depth) =>
        string.Concat(Enumerable.Repeat("{\"a\":", depth - 1)) + "{}" + new string('}', depth - 1);
}
