namespace HartsyInference.LLM.OutputParsing;

/// <summary>What <see cref="SvgOutput.Extract"/> made of a model reply.</summary>
/// <param name="Svg">The document that is safe to hand on: the first complete <c>&lt;svg&gt;</c> of the reply, rebuilt from the elements and attributes
/// the allow-list names, or null when the reply holds none that parses.</param>
/// <param name="Raw">The same document as the model wrote it (closed first when the reply was cut), or null when there is none.</param>
/// <param name="Failure">Why <see cref="Svg"/> is null: no <c>&lt;svg</c> start, no closing tag, or the XML error.</param>
/// <param name="Removed">What the allow-list took out of the document, one line per kind, and how a cut reply was closed.</param>
/// <param name="WasCompleted">True when the reply stopped before its closing tag and the open elements were closed for it.</param>
public sealed record SvgExtraction(string? Svg, string? Raw, string? Failure, IReadOnlyList<string> Removed, bool WasCompleted)
{
    /// <summary>True when <see cref="Svg"/> holds a document.</summary>
    public bool IsValid => Svg is not null;
}
