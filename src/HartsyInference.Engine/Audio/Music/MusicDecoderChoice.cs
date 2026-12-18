using HartsyInference.Engine.Recipes;

namespace HartsyInference.Engine.Audio;

/// <summary>Reads the <see cref="Requests.MusicRequest.Decoder"/> a caller wrote into what it names, before anything loads.</summary>
internal static class MusicDecoderChoice
{
    /// <summary>The word for the decoder the checkpoint carries.</summary>
    internal const string Standard = "standard";

    /// <summary>What <paramref name="decoder"/> names: null for the checkpoint's own, the listed name it spells, or the full path of a local file that exists.</summary>
    /// <returns>The listed name or file path; null for the standard decoder.</returns>
    /// <exception cref="ArgumentException">The text is neither <c>standard</c>, a listed name nor a file that exists.</exception>
    internal static (string? Name, string? Path) Parse(string? decoder, MusicConstraints constraints)
    {
        if (string.IsNullOrWhiteSpace(decoder) || string.Equals(decoder.Trim(), Standard, StringComparison.OrdinalIgnoreCase))
        {
            return (null, null);
        }
        string text = decoder.Trim();
        string? listed = constraints.Decoders?.FirstOrDefault(name => string.Equals(name, text, StringComparison.OrdinalIgnoreCase));
        if (listed is not null)
        {
            return (listed, null);
        }
        if (File.Exists(text))
        {
            return (null, System.IO.Path.GetFullPath(text));
        }
        string names = string.Join(", ", new[] { Standard }.Concat(constraints.Decoders ?? []));
        throw new ArgumentException($"The decoder '{text}' is not one of {names}, and no file has that path.", nameof(Requests.MusicRequest.Decoder));
    }
}
