using HartsyInference.LLM.OutputParsing;
using Xunit;

namespace HartsyInference.LLM.Tests.DeepseekOcr;

/// <summary>An image-to-SVG model's reply is untrusted text: the first well-formed document is taken out of it, DTDs and entities are refused, and
/// anything a viewer would run or fetch is reported.</summary>
public sealed class SvgOutputTests
{
    private const string Plain = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\"><path d=\"M0 0 L10 10\" fill=\"#f00\"/></svg>";

    [Fact]
    public void Extract_TakesTheDocumentOutOfSurroundingText()
    {
        SvgExtraction found = SvgOutput.Extract("Here it is:\n" + Plain + "\nDone.");
        Assert.True(found.IsValid);
        Assert.Equal(Plain, found.Svg);
        Assert.Empty(found.Findings);
    }

    [Fact]
    public void Extract_ReportsAReplyThatStoppedBeforeItsClosingTag()
    {
        SvgExtraction found = SvgOutput.Extract(Plain[..^6]);
        Assert.False(found.IsValid);
        Assert.Contains("never closed", found.Failure);
    }

    [Fact]
    public void Extract_ReportsAReplyWithNoSvg()
    {
        SvgExtraction found = SvgOutput.Extract("I cannot draw that.");
        Assert.False(found.IsValid);
        Assert.Contains("no <svg>", found.Failure);
    }

    [Fact]
    public void Extract_ReportsMalformedXml()
    {
        SvgExtraction found = SvgOutput.Extract("<svg xmlns=\"http://www.w3.org/2000/svg\"><g></svg>");
        Assert.False(found.IsValid);
        Assert.Contains("not well-formed", found.Failure);
    }

    [Fact]
    public void Extract_TriesLaterClosingTagsForANestedSvg()
    {
        string nested = "<svg xmlns=\"http://www.w3.org/2000/svg\"><svg x=\"1\"><rect width=\"1\" height=\"1\"/></svg></svg>";
        Assert.Equal(nested, SvgOutput.Extract(nested).Svg);
    }

    [Fact]
    public void Extract_DoesNotTakeASvgPrefixedNameForTheRoot()
    {
        Assert.Equal(Plain, SvgOutput.Extract("<svgfoo></svgfoo>" + Plain).Svg);
    }

    [Fact]
    public void Extract_RefusesADoctypeAndNeverExpandsAnEntity()
    {
        // A DTD with an external entity is the classic XXE; it is refused outright, not parsed and not fetched.
        string xxe = "<svg xmlns=\"http://www.w3.org/2000/svg\"><!DOCTYPE x [<!ENTITY a SYSTEM \"file:///etc/passwd\">]></svg>";
        Assert.False(SvgOutput.Extract(xxe).IsValid);
        string billion = "<!DOCTYPE svg [<!ENTITY a \"aaaa\"><!ENTITY b \"&a;&a;&a;&a;\">]><svg xmlns=\"http://www.w3.org/2000/svg\"><text>&b;</text></svg>";
        Assert.False(SvgOutput.Extract(billion).IsValid);
    }

    [Theory]
    [InlineData("<script>alert(1)</script>", "<script> element")]
    [InlineData("<rect onload=\"x()\" width=\"1\" height=\"1\"/>", "event handler attribute 'onload'")]
    [InlineData("<foreignObject><p/></foreignObject>", "<foreignObject> element")]
    [InlineData("<image href=\"http://example.com/a.png\"/>", "href that leaves the document")]
    [InlineData("<a href=\"javascript:alert(1)\"><rect/></a>", "href that leaves the document")]
    [InlineData("<rect fill=\"url(http://example.com/x)\"/>", "'fill' fetches from outside the document")]
    [InlineData("<style>@import url(http://example.com/x.css);</style>", "stylesheet that imports or fetches from outside the document")]
    public void Extract_ReportsWhatAViewerWouldRunOrFetch_AndLeavesTheDocumentAsWritten(string body, string finding)
    {
        string svg = "<svg xmlns=\"http://www.w3.org/2000/svg\">" + body + "</svg>";
        SvgExtraction found = SvgOutput.Extract(svg);
        Assert.True(found.IsValid);
        Assert.Equal(svg, found.Svg);
        Assert.Contains(finding, found.Findings);
    }

    [Fact]
    public void Extract_AllowsAnInlineDataImageAndAnInternalReference()
    {
        string svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\"><defs><path id=\"p\" d=\"M0 0\"/></defs>"
            + "<use href=\"#p\"/><image href=\"data:image/png;base64,AAAA\"/></svg>";
        Assert.Empty(SvgOutput.Extract(svg).Findings);
    }

    [Fact]
    public void Extract_NotesARootOutsideTheSvgNamespace()
    {
        SvgExtraction found = SvgOutput.Extract("<svg viewBox=\"0 0 1 1\"><rect/></svg>");
        Assert.True(found.IsValid);
        Assert.Contains(found.Findings, f => f.Contains("no xmlns"));
    }

    [Fact]
    public void IsDocument_IsTrueOnlyWhenTheWholeTextIsOneDocument()
    {
        Assert.True(SvgOutput.IsDocument("\n  " + Plain + "\n"));
        Assert.False(SvgOutput.IsDocument("Sure: " + Plain));
        Assert.False(SvgOutput.IsDocument(Plain + " trailing"));
        Assert.False(SvgOutput.IsDocument(string.Empty));
    }
}
