using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The metadata prefix of a Qwen4-trunk GGUF. The 35B-A3B chat release declares <c>qwen4exp</c>; Clef-2, which is the same trunk under a decision head,
/// declares <c>clef2</c> and carries the same <c>{arch}.*</c> keys. Every other file, and a file that names no architecture, reads as <c>qwen4exp</c> exactly as before.</summary>
internal static class Qwen4GgufArchitecture
{
    /// <summary>The architecture the chat release declares, and the one any file that does not name <see cref="Clef2"/> is read as.</summary>
    public const string Qwen4Exp = "qwen4exp";

    /// <summary>The architecture the Clef-2 decision release declares.</summary>
    public const string Clef2 = "clef2";

    /// <summary>The key prefix <paramref name="metadata"/> uses: <see cref="Clef2"/> for a Clef-2 file, <see cref="Qwen4Exp"/> otherwise.</summary>
    public static string Of(GgufMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        return string.Equals(metadata.GetString("general.architecture"), Clef2, StringComparison.Ordinal) ? Clef2 : Qwen4Exp;
    }
}
