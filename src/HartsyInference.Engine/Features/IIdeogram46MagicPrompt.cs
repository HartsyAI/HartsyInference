using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features;

/// <summary>What the Ideogram 4.6 pipeline needs of a magic prompt: one caption per request and the tokens it took. The released one is
/// <see cref="Ideogram46MagicPrompt"/>.</summary>
internal interface IIdeogram46MagicPrompt : IDisposable
{
    /// <summary>The prompt tokens the language model has read.</summary>
    int TokensIn { get; }

    /// <summary>The tokens it has written.</summary>
    int TokensOut { get; }

    /// <summary>The JSON caption for <paramref name="prompt"/> at the given output size, or the instruction caption of an edit of <paramref name="references"/>.</summary>
    string Expand(string prompt, int width, int height, IReadOnlyList<ImageData> references, ulong seed, CancellationToken cancel = default);
}
