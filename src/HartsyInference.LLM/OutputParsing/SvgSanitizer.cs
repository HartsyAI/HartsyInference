using System.Text;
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
    private const int MaxUseDepth = 16;
    private const long MaxExpandedElements = 2_000_000;
    private static readonly string[] ActiveMarkers = ["javascript:", "vbscript:", "expression(", "-moz-binding"];

    /// <summary>The CSS functions a value may call: colours, transforms, calculations, local gradients and filter functions. Anything that can name a
    /// resource (<c>image-set</c>, <c>src</c>, <c>image</c>, <c>cross-fade</c>, <c>element</c>, <c>paint</c>, <c>attr</c>, <c>env</c>) is not on it, and neither is a
    /// function nobody listed.</summary>
    private static readonly HashSet<string> CssFunctions = new(StringComparer.OrdinalIgnoreCase)
    {
        "rgb", "rgba", "hsl", "hsla", "hwb", "lab", "lch", "oklab", "oklch", "color", "calc", "min", "max", "clamp", "var",
        "matrix", "matrix3d", "translate", "translate3d", "translatex", "translatey", "translatez", "scale", "scale3d", "scalex", "scaley", "scalez",
        "rotate", "rotate3d", "rotatex", "rotatey", "rotatez", "skew", "skewx", "skewy", "perspective",
        "linear-gradient", "radial-gradient", "conic-gradient", "repeating-linear-gradient", "repeating-radial-gradient", "repeating-conic-gradient",
        "blur", "brightness", "contrast", "drop-shadow", "grayscale", "hue-rotate", "invert", "opacity", "saturate", "sepia",
        "cubic-bezier", "steps",
    };

    /// <summary>A function call in a CSS value: the name before an opening parenthesis.</summary>
    [GeneratedRegex(@"(?<![A-Za-z0-9_-])(?<name>-?[A-Za-z_][A-Za-z0-9_-]*)\s*\(", RegexOptions.CultureInvariant)]
    private static partial Regex FunctionCall();

    /// <summary>The target of a <c>url(...)</c>: after the opening, an optional quote and white space.</summary>
    [GeneratedRegex(@"url\s*\(\s*(?<quote>['""]?)\s*(?<target>[^'"")]*)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex UrlReference();

    /// <summary>The old Internet Explorer <c>behavior:</c> property, not a name that merely ends in it (<c>scroll-behavior</c>).</summary>
    [GeneratedRegex(@"(?<![A-Za-z0-9_-])behavior\s*:", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex BehaviorProperty();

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

            if (UseExpansionFailure(clean) is { } expansion)
            {
                error = expansion;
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

        if (name is "switch" or "a")
        {
            // A harmless wrapper: its children are kept as a group, and an outside link on it is removed with the other references below.
            Note(removed, $"<{name}> element unwrapped to <g>");
            name = "g";
        }
        else if (!SvgAllowList.Elements.Contains(name))
        {
            Note(removed, $"<{name}> element");
            return null;
        }

        string? text = null;
        if (name == "style")
        {
            text = string.Concat(source.Nodes().OfType<XText>().Select(t => t.Value));
            if (!StylesheetIsInert(text, removed, out string? kept))
            {
                Note(removed, "<style> element that imports, fetches or hides what it does");
                return null;
            }

            text = kept;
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

    /// <summary>True when <paramref name="value"/> names nothing outside the document and calls only allow-listed CSS functions: no backslash (an escape can
    /// spell any name), no script marker, every <c>url(...)</c> a <c>#fragment</c>, and every other function on <see cref="CssFunctions"/>.</summary>
    private static bool ValueIsInert(string value)
    {
        if (value.Contains('\\'))
        {
            return false;
        }

        foreach (string marker in ActiveMarkers)
        {
            if (value.Contains(marker, StringComparison.OrdinalIgnoreCase))
            {
                return false;
            }
        }

        if (BehaviorProperty().IsMatch(value))
        {
            return false;
        }

        foreach (Match call in FunctionCall().Matches(value))
        {
            string function = call.Groups["name"].Value;
            if (!string.Equals(function, "url", StringComparison.OrdinalIgnoreCase) && !CssFunctions.Contains(function))
            {
                return false;
            }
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

    /// <summary>Whether the stylesheet <paramref name="css"/> is inert once its at-rules are taken out: an <c>@import</c> refuses the whole sheet, any other at-rule
    /// (<c>@font-face</c>, <c>@media</c>, ...) is dropped alone, and what remains has to pass <see cref="ValueIsInert"/>.</summary>
    private static bool StylesheetIsInert(string css, List<string> removed, out string kept)
    {
        kept = css;
        if (css.Contains('\\') || css.Contains("@import", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        kept = DropAtRules(css, out int dropped);
        if (dropped > 0)
        {
            Note(removed, $"{dropped} at-rule(s) in a <style> element");
        }

        return ValueIsInert(kept);
    }

    /// <summary>The stylesheet without its at-rules: a statement rule ends at its semicolon, a block rule at its closing brace.</summary>
    private static string DropAtRules(string css, out int dropped)
    {
        dropped = 0;
        StringBuilder output = new(css.Length);
        int i = 0;
        char quote = '\0';
        while (i < css.Length)
        {
            char c = css[i];
            if (quote != '\0')
            {
                output.Append(c);
                if (c == quote)
                {
                    quote = '\0';
                }

                i++;
            }
            else if (c is '"' or '\'')
            {
                quote = c;
                output.Append(c);
                i++;
            }
            else if (c == '/' && i + 1 < css.Length && css[i + 1] == '*')
            {
                int end = css.IndexOf("*/", i + 2, StringComparison.Ordinal);
                i = end < 0 ? css.Length : end + 2;
            }
            else if (c == '@')
            {
                dropped++;
                i = EndOfAtRule(css, i);
            }
            else
            {
                output.Append(c);
                i++;
            }
        }

        return output.ToString();
    }

    private static int EndOfAtRule(string css, int start)
    {
        int depth = 0;
        char quote = '\0';
        for (int i = start; i < css.Length; i++)
        {
            char c = css[i];
            if (quote != '\0')
            {
                if (c == quote)
                {
                    quote = '\0';
                }
            }
            else if (c is '"' or '\'')
            {
                quote = c;
            }
            else if (c == '{')
            {
                depth++;
            }
            else if (c == '}' && --depth <= 0)
            {
                return i + 1;
            }
            else if (c == ';' && depth == 0)
            {
                return i + 1;
            }
        }

        return css.Length;
    }

    /// <summary>The reason a <c>&lt;use&gt;</c> reference graph cannot be kept: a cycle, a chain deeper than <see cref="MaxUseDepth"/>, or more elements
    /// than <see cref="MaxExpandedElements"/> once every reference is expanded (the way a few nested groups of uses grow into billions). Null when it can.</summary>
    private static string? UseExpansionFailure(XElement root)
    {
        Dictionary<string, XElement> byId = new(StringComparer.Ordinal);
        foreach (XElement element in root.DescendantsAndSelf())
        {
            if ((string?)element.Attribute("id") is { Length: > 0 } id)
            {
                byId.TryAdd(id, element);
            }
        }

        Dictionary<XElement, (long Size, int Depth)> measured = [];
        HashSet<XElement> active = [];
        try
        {
            Measure(root, byId, measured, active);
        }
        catch (InvalidDataException ex)
        {
            return ex.Message;
        }

        return null;
    }

    /// <summary>The element count of <paramref name="element"/> with every <c>use</c> expanded, and the deepest chain of references under it.</summary>
    private static (long Size, int Depth) Measure(XElement element, Dictionary<string, XElement> byId, Dictionary<XElement, (long Size, int Depth)> measured,
        HashSet<XElement> active)
    {
        if (measured.TryGetValue(element, out (long Size, int Depth) known))
        {
            return known;
        }

        if (!active.Add(element))
        {
            throw new InvalidDataException("a <use> reference leads back to the element that holds it.");
        }

        long size = 1;
        int depth = 0;
        foreach (XElement child in element.Elements())
        {
            (long childSize, int childDepth) = Measure(child, byId, measured, active);
            size += childSize;
            depth = Math.Max(depth, childDepth);
        }

        if (element.Name.LocalName == "use" && ((string?)element.Attribute("href") ?? (string?)element.Attribute(Xlink + "href")) is { } target
            && target.StartsWith('#') && byId.TryGetValue(target[1..], out XElement? referenced))
        {
            (long referencedSize, int referencedDepth) = Measure(referenced, byId, measured, active);
            size += referencedSize;
            depth = Math.Max(depth, referencedDepth + 1);
        }

        active.Remove(element);
        if (depth > MaxUseDepth)
        {
            throw new InvalidDataException($"<use> references nest deeper than {MaxUseDepth} levels.");
        }

        if (size > MaxExpandedElements)
        {
            throw new InvalidDataException($"the <use> references expand to more than {MaxExpandedElements} elements.");
        }

        measured[element] = (size, depth);
        return (size, depth);
    }

    private static void Note(List<string> removed, string finding)
    {
        if (removed.Count < MaxRemovedNotes && !removed.Contains(finding))
        {
            removed.Add(finding);
        }
    }
}
