using System.Xml.Linq;
using HartsyInference.LLM.OutputParsing;
using Xunit;

namespace HartsyInference.LLM.Tests.DeepseekOcr;

/// <summary>An image-to-SVG model's reply is untrusted text: the first well-formed document is taken out of it, DTDs and entities are refused, and the document
/// is rebuilt from an allow-list, so what a viewer would run or fetch is removed and reported.</summary>
public sealed class SvgOutputTests
{
    private const string Ns = "http://www.w3.org/2000/svg";
    private const string Plain = "<svg xmlns=\"" + Ns + "\" viewBox=\"0 0 10 10\"><path d=\"M0 0 L10 10\" fill=\"#f00\"/></svg>";

    private static XDocument Parse(string? svg) => XDocument.Parse(svg!);

    private static string Wrap(string body) => "<svg xmlns=\"" + Ns + "\">" + body + "</svg>";

    [Fact]
    public void Extract_TakesTheDocumentOutOfSurroundingText_AndKeepsTheRawDocument()
    {
        SvgExtraction found = SvgOutput.Extract("Here it is:\n" + Plain + "\nDone.");
        Assert.True(found.IsValid);
        Assert.Equal(Plain, found.Raw);
        XElement path = Assert.Single(Parse(found.Svg).Descendants(XName.Get("path", Ns)));
        Assert.Equal("M0 0 L10 10", (string?)path.Attribute("d"));
        Assert.Equal("0 0 10 10", (string?)Parse(found.Svg).Root!.Attribute("viewBox"));
        Assert.Empty(found.Removed);
    }

    [Fact]
    public void Extract_ReportsAReplyThatEndedBeforeItsClosingTag()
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
        SvgExtraction found = SvgOutput.Extract(Wrap("<g>").Replace("</svg>", "</svg>", StringComparison.Ordinal));
        Assert.False(found.IsValid);
        Assert.Contains("not well-formed", found.Failure);
    }

    [Fact]
    public void Extract_TriesLaterClosingTagsForANestedSvg()
    {
        SvgExtraction found = SvgOutput.Extract(Wrap("<svg x=\"1\"><rect width=\"1\" height=\"1\"/></svg>"));
        Assert.True(found.IsValid);
        Assert.Equal(2, Parse(found.Svg).Descendants(XName.Get("svg", Ns)).Count());
    }

    [Fact]
    public void Extract_DoesNotTakeASvgPrefixedNameForTheRoot()
    {
        Assert.Equal(Plain, SvgOutput.Extract("<svgfoo></svgfoo>" + Plain).Raw);
    }

    [Fact]
    public void Extract_RefusesADoctypeAndNeverExpandsAnEntity()
    {
        string xxe = "<svg xmlns=\"" + Ns + "\"><!DOCTYPE x [<!ENTITY a SYSTEM \"file:///etc/passwd\">]></svg>";
        Assert.False(SvgOutput.Extract(xxe).IsValid);
        string billion = "<!DOCTYPE svg [<!ENTITY a \"aaaa\"><!ENTITY b \"&a;&a;&a;&a;\">]><svg xmlns=\"" + Ns + "\"><text>&b;</text></svg>";
        Assert.False(SvgOutput.Extract(billion).IsValid);
    }

    [Theory]
    [InlineData("<script>alert(1)</script>", "<script> element")]
    [InlineData("<rect onload=\"x()\" width=\"1\" height=\"1\"/>", "event handler attribute 'onload'")]
    [InlineData("<foreignObject><p/></foreignObject>", "<foreignObject> element")]
    [InlineData("<image href=\"http://example.com/a.png\"/>", "href that leaves the document")]
    [InlineData("<image href=\"data:image/svg+xml;base64,AAAA\"/>", "href that leaves the document")]
    [InlineData("<use href=\"data:text/html;base64,AAAA\"/>", "href that leaves the document")]
    [InlineData("<a href=\"javascript:alert(1)\"><rect/></a>", "<a> element")]
    [InlineData("<set attributeName=\"href\" to=\"javascript:x\"/>", "<set> element")]
    [InlineData("<rect fill=\"url(http://example.com/x)\"/>", "attribute 'fill' that fetches from outside the document or hides what it does")]
    [InlineData("<rect fill=\"url('http://example.com/x')\"/>", "attribute 'fill' that fetches from outside the document or hides what it does")]
    [InlineData("<rect fill=\"url( &quot;//example.com/x&quot; )\"/>", "attribute 'fill' that fetches from outside the document or hides what it does")]
    [InlineData("<rect style=\"fill:url(http://example.com/x)\"/>", "attribute 'style' that fetches from outside the document or hides what it does")]
    [InlineData("<rect style=\"width:expression(alert(1))\"/>", "attribute 'style' that fetches from outside the document or hides what it does")]
    [InlineData("<rect xlink:href=\"http://example.com\" xmlns:xlink=\"http://www.w3.org/1999/xlink\"/>", "xlink:href that leaves the document")]
    [InlineData("<style>@import url(http://example.com/x.css);</style>", "<style> element that imports, fetches or hides what it does")]
    [InlineData("<style>a{}</style><script>alert(1)</script>", "<script> element")]
    [InlineData("<style>a{background:url('http://example.com/x')}</style>", "<style> element that imports, fetches or hides what it does")]
    [InlineData("<style type=\"text/css\">a{b:u\\72l(http://x)}</style>", "<style> element that imports, fetches or hides what it does")]
    [InlineData("<rect onclick=\"x()\"/>", "event handler attribute 'onclick'")]
    public void Extract_RemovesWhatAViewerWouldRunOrFetch_AndSaysSo(string body, string removed)
    {
        SvgExtraction found = SvgOutput.Extract(Wrap(body));
        Assert.True(found.IsValid);
        Assert.Contains(removed, found.Removed);
        string output = found.Svg!;
        foreach (string leak in new[] { "script", "javascript", "example.com", "foreignObject", "onload", "onclick", "expression", "svg+xml", "text/html" })
        {
            Assert.DoesNotContain(leak, output, StringComparison.OrdinalIgnoreCase);
        }
    }

    [Fact]
    public void Extract_ReadsEveryNodeAfterAStyle_SoAScriptBehindItIsRemoved()
    {
        SvgExtraction found = SvgOutput.Extract(Wrap("<style>a{fill:red}</style><script>x()</script><rect width=\"1\" height=\"1\"/>"));
        XDocument document = Parse(found.Svg);
        Assert.Empty(document.Descendants(XName.Get("script", Ns)));
        Assert.Single(document.Descendants(XName.Get("rect", Ns)));
        Assert.Contains("<script> element", found.Removed);
    }

    [Fact]
    public void Extract_DropsAnAttributeOfAStyleElementAndAnUnknownElementWithItsChildren()
    {
        SvgExtraction found = SvgOutput.Extract(Wrap("<style onload=\"x()\" src=\"http://example.com\">a{fill:red}</style><weird><rect/></weird>"));
        XDocument document = Parse(found.Svg);
        XElement style = Assert.Single(document.Descendants(XName.Get("style", Ns)));
        Assert.Empty(style.Attributes());
        Assert.Empty(document.Descendants(XName.Get("rect", Ns)));
        Assert.Contains("<weird> element", found.Removed);
    }

    [Fact]
    public void Extract_KeepsAnInlineDataImageAnInternalReferenceAndAFragmentUrl()
    {
        string svg = "<svg xmlns=\"" + Ns + "\" xmlns:xlink=\"http://www.w3.org/1999/xlink\"><defs><path id=\"p\" d=\"M0 0\"/>"
            + "<linearGradient id=\"g\"><stop offset=\"0\" stop-color=\"#000\"/></linearGradient></defs>"
            + "<use href=\"#p\"/><use xlink:href=\"#p\"/><rect fill=\"url(#g)\" width=\"1\" height=\"1\"/><image href=\"data:image/png;base64,AAAA\"/></svg>";
        SvgExtraction found = SvgOutput.Extract(svg);
        Assert.Empty(found.Removed);
        XDocument document = Parse(found.Svg);
        Assert.Equal(2, document.Descendants(XName.Get("use", Ns)).Count());
        Assert.Equal("url(#g)", (string?)Assert.Single(document.Descendants(XName.Get("rect", Ns))).Attribute("fill"));
        Assert.StartsWith("data:image/png", (string?)Assert.Single(document.Descendants(XName.Get("image", Ns))).Attribute("href"), StringComparison.Ordinal);
    }

    [Fact]
    public void Extract_AddsTheNamespaceAMissingXmlnsLeft()
    {
        SvgExtraction found = SvgOutput.Extract("<svg viewBox=\"0 0 1 1\"><rect/></svg>");
        Assert.True(found.IsValid);
        Assert.Equal(XName.Get("svg", Ns), Parse(found.Svg).Root!.Name);
        Assert.Contains(found.Removed, f => f.Contains("namespace was missing"));
    }

    [Fact]
    public void Extract_RefusesARootInAnotherNamespaceAndADocumentNestedTooDeep()
    {
        Assert.False(SvgOutput.Extract("<svg xmlns=\"http://example.com/x\"><rect/></svg>").IsValid);
        string deep = Wrap(string.Concat(Enumerable.Repeat("<g>", 200)) + string.Concat(Enumerable.Repeat("</g>", 200)));
        SvgExtraction found = SvgOutput.Extract(deep);
        Assert.False(found.IsValid);
        Assert.Contains("nests deeper", found.Failure);
    }

    [Fact]
    public void Extract_ClosesAReplyCutAtTheTokenLimit_AfterDroppingItsUnfinishedElement()
    {
        string cut = "<svg xmlns=\"" + Ns + "\"><g fill=\"red\"><rect width=\"1\" height=\"1\"/><path d=\"M0 0 L1";
        SvgExtraction found = SvgOutput.Extract(cut, stoppedAtLimit: true);
        Assert.True(found.IsValid);
        Assert.True(found.WasCompleted);
        XDocument document = Parse(found.Svg);
        Assert.Single(document.Descendants(XName.Get("rect", Ns)));
        Assert.Empty(document.Descendants(XName.Get("path", Ns)));
        Assert.Contains(found.Removed, note => note.Contains("token limit"));
        Assert.EndsWith("</svg>", found.Raw, StringComparison.Ordinal);
    }

    [Fact]
    public void Extract_ReportsACutReplyItCannotCloseSafely()
    {
        SvgExtraction found = SvgOutput.Extract("<svg xmlns=\"" + Ns + "\"><g></h><rect", stoppedAtLimit: true);
        Assert.False(found.IsValid);
        Assert.Contains("token limit", found.Failure);
        Assert.False(SvgOutput.Extract("<svg xmlns=\"" + Ns + "\" viewBox=\"0 0", stoppedAtLimit: true).IsValid);
    }

    [Fact]
    public void Extract_DoesNotCloseAReplyThatEndedOnItsOwn()
    {
        SvgExtraction found = SvgOutput.Extract("<svg xmlns=\"" + Ns + "\"><g>", stoppedAtLimit: false);
        Assert.False(found.IsValid);
        Assert.False(found.WasCompleted);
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
