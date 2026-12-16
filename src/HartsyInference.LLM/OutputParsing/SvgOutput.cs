using System.Xml;

namespace HartsyInference.LLM.OutputParsing;

/// <summary>What <see cref="SvgOutput.Extract"/> found in a model reply.</summary>
/// <param name="Svg">The first complete <c>&lt;svg&gt;…&lt;/svg&gt;</c> document in the reply, as written (nothing is rewritten), or null when there is none that parses.</param>
/// <param name="Failure">Why <see cref="Svg"/> is null: no <c>&lt;svg</c> start, no closing tag (a reply that stopped at its token limit), or the XML error.</param>
/// <param name="Findings">Things in a parsed document a viewer might act on or fetch: scripts, event handler attributes, <c>foreignObject</c> and embedded
/// content, references that leave the document, and stylesheet imports. They are reported, not removed.</param>
public sealed record SvgExtraction(string? Svg, string? Failure, IReadOnlyList<string> Findings)
{
    /// <summary>True when <see cref="Svg"/> holds a well-formed document.</summary>
    public bool IsValid => Svg is not null;
}

/// <summary>Finds and checks the SVG document in a text reply. A model's SVG is untrusted text: it is parsed as XML with DTDs and entity expansion refused and
/// no resolver, so nothing is fetched or run, and the engine only ever reads it.</summary>
public static class SvgOutput
{
    /// <summary>The SVG namespace.</summary>
    public const string Namespace = "http://www.w3.org/2000/svg";

    private const int MaxClosingTagsTried = 64;
    private static readonly HashSet<string> ActiveElements = new(StringComparer.OrdinalIgnoreCase) { "script", "foreignObject", "iframe", "object", "embed" };

    /// <summary>The first well-formed document that starts at the reply's first <c>&lt;svg</c> and ends at one of its <c>&lt;/svg&gt;</c> tags. A nested
    /// <c>&lt;svg&gt;</c> makes the first closing tag too early, so later ones are tried in turn.</summary>
    public static SvgExtraction Extract(string reply)
    {
        ArgumentNullException.ThrowIfNull(reply);
        int start = FindRoot(reply);
        if (start < 0) return new SvgExtraction(null, "The reply holds no <svg> element.", []);
        string? lastError = null;
        int tried = 0;
        for (int end = reply.IndexOf("</svg>", start, StringComparison.Ordinal); end >= 0 && tried < MaxClosingTagsTried;
            end = reply.IndexOf("</svg>", end + 1, StringComparison.Ordinal), tried++)
        {
            string candidate = reply[start..(end + "</svg>".Length)];
            if (TryParse(candidate, out List<string> findings, out string? error))
                return new SvgExtraction(candidate, null, findings);
            lastError = error;
        }

        return new SvgExtraction(null, lastError is null
            ? "The <svg> element is never closed: the reply stopped before its </svg> (it may have hit the token limit)."
            : $"The <svg> element is not well-formed XML: {lastError}", []);
    }

    /// <summary>True when the whole of <paramref name="text"/>, ignoring surrounding white space, is one well-formed SVG document. A caller that names its
    /// output by content uses it to choose a <c>.svg</c> extension.</summary>
    public static bool IsDocument(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        string trimmed = text.Trim();
        return trimmed.StartsWith("<svg", StringComparison.Ordinal) && TryParse(trimmed, out _, out _);
    }

    private static int FindRoot(string text)
    {
        for (int i = text.IndexOf("<svg", StringComparison.Ordinal); i >= 0; i = text.IndexOf("<svg", i + 1, StringComparison.Ordinal))
        {
            // "<svg" must be the whole element name: followed by white space, a slash or the closing bracket.
            int after = i + 4;
            if (after >= text.Length || char.IsWhiteSpace(text[after]) || text[after] is '>' or '/') return i;
        }

        return -1;
    }

    private static bool TryParse(string document, out List<string> findings, out string? error)
    {
        findings = [];
        error = null;
        XmlReaderSettings settings = new()
        {
            DtdProcessing = DtdProcessing.Prohibit,   // no DOCTYPE, so no external entity and no entity expansion
            XmlResolver = null,
            MaxCharactersFromEntities = 0,
            MaxCharactersInDocument = 256L * 1024 * 1024,
            IgnoreComments = true,
            IgnoreProcessingInstructions = true,
        };
        try
        {
            using StringReader text = new(document);
            using XmlReader reader = XmlReader.Create(text, settings);
            bool rootSeen = false;
            while (reader.Read())
            {
                if (reader.NodeType != XmlNodeType.Element) continue;
                if (!rootSeen)
                {
                    rootSeen = true;
                    if (!string.Equals(reader.LocalName, "svg", StringComparison.Ordinal))
                    {
                        error = $"the root element is <{reader.Name}>, not <svg>.";
                        return false;
                    }

                    if (reader.NamespaceURI.Length == 0) findings.Add("The root <svg> has no xmlns, so a browser or viewer will not draw it as SVG.");
                    else if (!string.Equals(reader.NamespaceURI, Namespace, StringComparison.Ordinal))
                        findings.Add($"The root <svg> is in the namespace '{reader.NamespaceURI}', not the SVG one.");
                }

                Inspect(reader, findings);
            }

            return rootSeen;
        }
        catch (XmlException ex)
        {
            error = ex.Message;
            return false;
        }
    }

    private static void Inspect(XmlReader reader, List<string> findings)
    {
        if (ActiveElements.Contains(reader.LocalName)) AddOnce(findings, $"<{reader.LocalName}> element");
        if (string.Equals(reader.LocalName, "style", StringComparison.OrdinalIgnoreCase) && !reader.IsEmptyElement)
        {
            string css = reader.ReadElementContentAsString();
            if (css.Contains("@import", StringComparison.OrdinalIgnoreCase) || css.Contains("url(http", StringComparison.OrdinalIgnoreCase)
                || css.Contains("url(//", StringComparison.OrdinalIgnoreCase))
                AddOnce(findings, "stylesheet that imports or fetches from outside the document");
            return;
        }

        if (!reader.HasAttributes) return;
        for (bool more = reader.MoveToFirstAttribute(); more; more = reader.MoveToNextAttribute())
        {
            string name = reader.LocalName;
            string value = reader.Value.Trim();
            if (name.Length > 2 && name.StartsWith("on", StringComparison.OrdinalIgnoreCase) && reader.NamespaceURI.Length == 0)
                AddOnce(findings, $"event handler attribute '{name}'");
            else if (string.Equals(name, "href", StringComparison.OrdinalIgnoreCase) && value.Length > 0 && !value.StartsWith('#')
                && !value.StartsWith("data:image/", StringComparison.OrdinalIgnoreCase))
                AddOnce(findings, "href that leaves the document");
            else if (value.StartsWith("javascript:", StringComparison.OrdinalIgnoreCase))
                AddOnce(findings, "javascript: URL");
            else if (value.Contains("url(http", StringComparison.OrdinalIgnoreCase) || value.Contains("url(//", StringComparison.OrdinalIgnoreCase))
                AddOnce(findings, $"'{name}' fetches from outside the document");
        }

        reader.MoveToElement();
    }

    private static void AddOnce(List<string> findings, string finding)
    {
        if (!findings.Contains(finding)) findings.Add(finding);
    }
}
