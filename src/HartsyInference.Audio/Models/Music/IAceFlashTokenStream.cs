namespace HartsyInference.Audio.Models.Music;

/// <summary>The language model as <see cref="AceFlashSongWriter"/> sees it: text to ids and back, and one stage sampled token by token.</summary>
internal interface IAceFlashTokenStream
{
    /// <summary>Encodes text, special tokens by their literals.</summary>
    int[] Encode(string text);

    /// <summary>Decodes ids with the special tokens written out.</summary>
    string Decode(IReadOnlyList<int> ids);

    /// <summary>Reads <paramref name="prefix"/> and then yields the stage's tokens one at a time, drawn by the stage's rules from <paramref name="seed"/>. The penalty counts
    /// <paramref name="written"/>, which the caller extends with each token before it asks for the next.</summary>
    IEnumerable<int> Sample(AceFlashStage stage, int[] prefix, IReadOnlyList<int> written, AceFlashSampling sampling, long seed, CancellationToken cancel);
}
