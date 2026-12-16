using System.Xml;

namespace HartsyInference.LLM.OutputParsing;

/// <summary>Finds the SVG document in a text reply and cleans it. A model's SVG is untrusted text: it is parsed as XML with DTDs and entity expansion refused and
/// no resolver, and rebuilt from an allow-list of elements and attributes, so scripts, event handlers, foreign content and references that leave the document are
/// gone from what is handed on. The engine only reads it; nothing is fetched or run.</summary>
public static class SvgOutput
{
    /// <summary>The SVG namespace.</summary>
    public const string Namespace = "http://www.w3.org/2000/svg";

    private const int MaxClosingTagsTried = 64;

    /// <summary>The first well-formed document that starts at the reply's first <c>&lt;svg</c> and ends at one of its <c>&lt;/svg&gt;</c> tags. A nested
    /// <c>&lt;svg&gt;</c> makes the first closing tag too early, so later ones are tried in turn.</summary>
    /// <param name="stoppedAtLimit">True when the reply was cut at its token limit: a document that never closed is then closed after dropping its last
    /// unfinished element, when that gives a well-formed document, and is an error otherwise.</param>
    public static SvgExtraction Extract(string reply, bool stoppedAtLimit = false)
    {
        ArgumentNullException.ThrowIfNull(reply);
        int start = FindRoot(reply);
        if (start < 0)
        {
            return Failed("The reply holds no <svg> element.");
        }

        string? lastError = null;
        int tried = 0;
        for (int end = reply.IndexOf("</svg>", start, StringComparison.Ordinal); end >= 0 && tried < MaxClosingTagsTried;
            end = reply.IndexOf("</svg>", end + 1, StringComparison.Ordinal), tried++)
        {
            string candidate = reply[start..(end + "</svg>".Length)];
            if (SvgSanitizer.TryClean(candidate, out string? cleaned, out List<string> removed, out string? error))
            {
                return new SvgExtraction(cleaned, candidate, null, removed, false);
            }

            lastError = error;
        }

        // A reply the limit cut is closed even when a nested <svg> closed inside it: the first </svg> then ended the inner element, not the document.
        if (stoppedAtLimit)
        {
            return Complete(reply[start..]);
        }

        return Failed(lastError is not null
            ? $"The <svg> element is not well-formed XML: {lastError}"
            : "The <svg> element is never closed: the reply ended before its </svg>.");
    }

    /// <summary>True when the whole of <paramref name="text"/>, ignoring surrounding white space, is one well-formed SVG document. A caller that names its
    /// output by content uses it to choose a <c>.svg</c> extension.</summary>
    public static bool IsDocument(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        string trimmed = text.Trim();
        return trimmed.StartsWith("<svg", StringComparison.Ordinal) && SvgSanitizer.TryClean(trimmed, out _, out _, out _);
    }

    private static SvgExtraction Complete(string cut)
    {
        int lastTag = cut.LastIndexOf('>');
        if (lastTag < 0)
        {
            return Failed("The reply was cut at its token limit inside the first <svg> tag; there is nothing to close.");
        }

        string kept = cut[..(lastTag + 1)];
        List<string> open = OpenElements(kept);
        string closed = kept + string.Concat(open.AsEnumerable().Reverse().Select(name => $"</{name}>"));
        if (!SvgSanitizer.TryClean(closed, out string? cleaned, out List<string> removed, out string? error))
        {
            return Failed($"The reply was cut at its token limit and cannot be closed into a well-formed document: {error}");
        }

        removed.Insert(0, $"the reply stopped at the token limit: its last unfinished element was dropped and {open.Count} open element(s) were closed");
        return new SvgExtraction(cleaned, closed, null, removed, true);
    }

    /// <summary>The names of the elements still open where <paramref name="text"/> ends, outermost first; an error part-way ends the walk where it stands.</summary>
    private static List<string> OpenElements(string text)
    {
        List<string> open = [];
        XmlReaderSettings settings = new() { DtdProcessing = DtdProcessing.Prohibit, XmlResolver = null, MaxCharactersFromEntities = 0 };
        try
        {
            using StringReader input = new(text);
            using XmlReader reader = XmlReader.Create(input, settings);
            while (reader.Read())
            {
                if (reader.NodeType == XmlNodeType.Element && !reader.IsEmptyElement)
                {
                    open.Add(reader.Name);
                }
                else if (reader.NodeType == XmlNodeType.EndElement && open.Count > 0)
                {
                    open.RemoveAt(open.Count - 1);
                }
            }
        }
        catch (XmlException)
        {
            // Truncated input ends in this exception; the caller parses the closed text, which reports a real fault.
        }

        return open;
    }

    private static int FindRoot(string text)
    {
        for (int i = text.IndexOf("<svg", StringComparison.Ordinal); i >= 0; i = text.IndexOf("<svg", i + 1, StringComparison.Ordinal))
        {
            // "<svg" must be the whole element name: followed by white space, a slash or the closing bracket.
            int after = i + 4;
            if (after >= text.Length || char.IsWhiteSpace(text[after]) || text[after] is '>' or '/')
            {
                return i;
            }
        }

        return -1;
    }

    private static SvgExtraction Failed(string reason) => new(null, null, reason, [], false);
}
