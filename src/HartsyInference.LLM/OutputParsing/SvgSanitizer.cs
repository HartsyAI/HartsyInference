using System.Text.RegularExpressions;
using System.Xml;
using System.Xml.Linq;

namespace HartsyInference.LLM.OutputParsing;

/// <summary>Parses an SVG document as untrusted XML and rebuilds it from the allow-list: DTDs and entities are refused, nothing is resolved, and
/// every element, attribute and reference the list does not name is left out and counted.</summary>
internal static partial class SvgSanitizer
{
    private const int MaxDepth = 128;
    private const int MaxAttributeLength = 4 * 1024 * 1024;
    private const int MaxRemovedNotes = 40;
    private static readonly XNamespace Svg = SvgOutput.Namespace;
    private static readonly XNamespace Xlink = "http://www.w3.org/1999/xlink";
    private static readonly string[] ActiveMarkers = ["javascript:", "vbscript:", "expression(", "@import", "behavior:", "-moz-binding"];

    [GeneratedRegex(@"url\s*\(\s*(?<quote>['""]?)\s*(?<target>[^'"")]*)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex UrlReference();

    [GeneratedRegex(@"^data:image/(png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/=\s]*$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex DataImage();

    /// <summary>The cleaned document for <paramref name="document"/>, or false with the reason. <paramref name="removed"/> lists what was left out.</summary>
    public static bool TryClean(string document, out string? cleaned, out List<string> removed, out string? error)
    {
        removed = [];
        cleaned = null;
        error = null;
        XDocument parsed;
        try
        {
            XmlReaderSettings settings = new()
            {
                DtdProcessing = DtdProcessing.Prohibit,   // no DOCTYPE, so no external entity and no entity expansion
                XmlResolver = null,
                MaxCharactersFromEntities = 0,
                MaxCharactersInDocument = 256L * 1024 * 1024,
                IgnoreComments = true,
                IgnoreProcessingInstructions = true,
            };
            using StringReader text = new(document);
            using XmlReader reader = XmlReader.Create(text, settings);
            parsed = XDocument.Load(reader, LoadOptions.None);
        }
        catch (XmlException ex)
        {
            error = ex.Message;
            return false;
        }

        XElement? root = parsed.Root;
        if (root is null || !string.Equals(root.Name.LocalName, "svg", StringComparison.Ordinal))
        {
            error = $"the root element is <{root?.Name.LocalName}>, not <svg>.";
            return false;
        }

        if (root.Name.Namespace != XNamespace.None && root.Name.Namespace != Svg)
        {
            error = $"the root <svg> is in the namespace '{root.Name.Namespace.NamespaceName}', not the SVG one.";
            return false;
        }

        if (root.Name.Namespace == XNamespace.None)
        {
            Note(removed, "the SVG namespace was missing on <svg> and was added");
        }

        try
        {
            XElement? clean = Clean(root, 0, removed);
            if (clean is null)
            {
                error = "nothing of the document is left after the allow-list.";
                return false;
            }

            clean.SetAttributeValue(XNamespace.Xmlns + "xlink", Xlink.NamespaceName);
            cleaned = clean.ToString(SaveOptions.DisableFormatting);
            return true;
        }
        catch (InvalidDataException ex)
        {
            error = ex.Message;
            return false;
        }
    }

    private static XElement? Clean(XElement source, int depth, List<string> removed)
    {
        if (depth > MaxDepth)
        {
            throw new InvalidDataException($"the document nests deeper than {MaxDepth} elements.");
        }

        string name = source.Name.LocalName;
        if (source.Name.Namespace != XNamespace.None && source.Name.Namespace != Svg)
        {
            Note(removed, $"element '{name}' of the namespace '{source.Name.Namespace.NamespaceName}'");
            return null;
        }

        if (!SvgAllowList.Elements.Contains(name))
        {
            Note(removed, $"<{name}> element");
            return null;
        }

        string? text = null;
        if (name == "style")
        {
            text = string.Concat(source.Nodes().OfType<XText>().Select(t => t.Value));
            if (!StylesheetIsInert(text))
            {
                Note(removed, "<style> element that imports, fetches or hides what it does");
                return null;
            }
        }

        XElement clean = new(Svg + name);
        foreach (XAttribute attribute in source.Attributes())
        {
            if (!attribute.IsNamespaceDeclaration && AttributeIsKept(attribute, name, removed))
            {
                clean.SetAttributeValue(attribute.Name.Namespace == XNamespace.None ? attribute.Name.LocalName : attribute.Name, attribute.Value);
            }
        }

        if (text is not null)
        {
            clean.Add(new XText(text));
            return clean;
        }

        foreach (XNode node in source.Nodes())
        {
            if (node is XElement child)
            {
                if (Clean(child, depth + 1, removed) is XElement kept)
                {
                    clean.Add(kept);
                }
            }
            else if (node is XText content && (SvgAllowList.TextElements.Contains(name) || string.IsNullOrWhiteSpace(content.Value)))
            {
                clean.Add(new XText(content.Value));
            }
        }

        return clean;
    }

    private static bool AttributeIsKept(XAttribute attribute, string element, List<string> removed)
    {
        string local = attribute.Name.LocalName;
        string value = attribute.Value;
        XNamespace space = attribute.Name.Namespace;
        if (space == XNamespace.None)
        {
            if (local.Length > 2 && local.StartsWith("on", StringComparison.OrdinalIgnoreCase))
            {
                Note(removed, $"event handler attribute '{local}'");
                return false;
            }

            if (string.Equals(local, "href", StringComparison.Ordinal))
            {
                return ReferenceIsKept(value, element, "href", removed);
            }

            if (!SvgAllowList.Attributes.Contains(local))
            {
                Note(removed, $"attribute '{local}'");
                return false;
            }
        }
        else if (space == Xlink && string.Equals(local, "href", StringComparison.Ordinal))
        {
            return ReferenceIsKept(value, element, "xlink:href", removed);
        }
        else if (space == XNamespace.Xml && local is "lang" or "space")
        {
            return true;
        }
        else
        {
            Note(removed, $"attribute '{local}' of the namespace '{space.NamespaceName}'");
            return false;
        }

        if (value.Length > MaxAttributeLength || !ValueIsInert(value))
        {
            Note(removed, $"attribute '{local}' that fetches from outside the document or hides what it does");
            return false;
        }

        return true;
    }

    private static bool ReferenceIsKept(string value, string element, string attribute, List<string> removed)
    {
        string trimmed = value.Trim();
        bool fragment = trimmed.Length > 1 && trimmed[0] == '#';
        bool image = SvgAllowList.ImageElements.Contains(element) && trimmed.Length <= MaxAttributeLength && DataImage().IsMatch(trimmed);
        if (fragment || image)
        {
            return true;
        }

        Note(removed, $"{attribute} that leaves the document");
        return false;
    }

    /// <summary>True when <paramref name="value"/> names nothing outside the document: every <c>url(…)</c> is a fragment and no script marker is in it.</summary>
    private static bool ValueIsInert(string value)
    {
        foreach (string marker in ActiveMarkers)
        {
            if (value.Contains(marker, StringComparison.OrdinalIgnoreCase))
            {
                return false;
            }
        }

        if (value.Contains('\\') && value.Contains("url", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        foreach (Match reference in UrlReference().Matches(value))
        {
            if (!reference.Groups["target"].Value.TrimStart().StartsWith('#'))
            {
                return false;
            }
        }

        return true;
    }

    private static bool StylesheetIsInert(string css) => !css.Contains('@') && !css.Contains('\\') && ValueIsInert(css);

    private static void Note(List<string> removed, string finding)
    {
        if (removed.Count < MaxRemovedNotes && !removed.Contains(finding))
        {
            removed.Add(finding);
        }
    }
}
