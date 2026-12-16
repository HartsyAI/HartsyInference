using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.DeepseekOcr;

/// <summary>The token layout of a DeepSeek-OCR-family prompt for one image: the begin-of-sentence token, then the text before the image, one
/// placeholder per vision row, then the text after (the processor's <c>plain</c> template, which adds no role markers).</summary>
public static class DeepseekOcrPrompt
{
    /// <summary>The literal the prompt text marks the image with; the processor's <c>image_token</c>.</summary>
    public const string ImageLiteral = "<image>";

    /// <summary>Begin-of-sentence literal.</summary>
    public const string BosLiteral = "<｜begin▁of▁sentence｜>";

    /// <summary>End-of-sentence literal, the token a finished reply ends with.</summary>
    public const string EosLiteral = "<｜end▁of▁sentence｜>";

    /// <summary>Tokenizes <paramref name="prompt"/>, which holds <see cref="ImageLiteral"/> once, into the ids the decoder prefills.</summary>
    /// <param name="tokenizer">The checkpoint's tokenizer.</param>
    /// <param name="prompt">For example <c>"&lt;image&gt; SVG:"</c>; text on either side of the marker is tokenized on its own, as the processor does.</param>
    /// <param name="imageTokenId">The id of <see cref="ImageLiteral"/> in the vocabulary.</param>
    /// <param name="placeholders">Vision rows the tower produced (<c>DeepEncoder.PlaceholderCount</c>).</param>
    /// <exception cref="ArgumentException">The prompt does not hold exactly one image marker.</exception>
    public static int[] Build(ILlmTokenizer tokenizer, string prompt, int imageTokenId, int placeholders)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(prompt);
        string[] parts = prompt.Split(ImageLiteral);
        if (parts.Length != 2)
            throw new ArgumentException($"The prompt must hold the image marker '{ImageLiteral}' exactly once, found {parts.Length - 1}.", nameof(prompt));
        if (placeholders <= 0) throw new ArgumentOutOfRangeException(nameof(placeholders), placeholders, "An image needs at least one placeholder.");
        int bos = tokenizer.SpecialId(BosLiteral) ?? tokenizer.BosId ?? throw new ArgumentException($"The tokenizer has no '{BosLiteral}' token.", nameof(tokenizer));
        List<int> ids = [bos];
        if (parts[0].Length > 0) ids.AddRange(tokenizer.Encode(parts[0], addSpecial: false));
        for (int i = 0; i < placeholders; i++) ids.Add(imageTokenId);
        if (parts[1].Length > 0) ids.AddRange(tokenizer.Encode(parts[1], addSpecial: false));
        return [.. ids];
    }
}
