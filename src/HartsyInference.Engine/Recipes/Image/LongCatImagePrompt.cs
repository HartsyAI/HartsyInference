using System.Text;
using System.Text.RegularExpressions;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>Builds LongCat-Image's text-encoder input from a prompt, as diffusers' <c>LongCatImagePipeline._encode_prompt</c> does:
/// text inside quotes is tokenized one character at a time (the model card's character-level text rendering), the prompt is cut
/// or right-padded to 512 tokens with the pad token, and the template's system prompt precedes it.</summary>
public static partial class LongCatImagePrompt
{
    /// <summary>Tokens the prompt is cut or padded to.</summary>
    public const int MaxTokens = LongCatImagePipeline.TextTokens;

    /// <summary>The text-to-image system prompt (diffusers <c>prompt_template_encode_prefix</c> between the role markers).</summary>
    private const string SystemPrompt =
        "system\nAs an image captioning expert, generate a descriptive text prompt based on an image content, "
        + "suitable for input to a text-to-image model.";

    /// <summary>Marks a word-internal apostrophe so it is not read as an opening quote (diffusers' placeholder trick).</summary>
    private const char ApostropheMark = '';

    [GeneratedRegex("[a-zA-Z]+'[a-zA-Z]+")]
    private static partial Regex WordInternalQuote();

    // One alternative per pair: an opening quote, anything but either quote of that pair, the closing quote (non-greedy).
    [GeneratedRegex("('[^']*?'|\"[^\"]*?\"|‘[^‘’]*?’|“[^“”]*?”)")]
    private static partial Regex QuotedSpan();

    /// <summary>Splits <paramref name="prompt"/> into (text, isQuoted) parts exactly as diffusers' <c>split_quotation</c> does.</summary>
    public static List<(string Text, bool Quoted)> SplitQuotation(string prompt)
    {
        string protectedPrompt = WordInternalQuote().Replace(prompt, m => m.Value.Replace('\'', ApostropheMark));
        List<(string, bool)> parts = [];
        int last = 0;
        foreach (Match match in QuotedSpan().Matches(protectedPrompt))
        {
            Add(protectedPrompt[last..match.Index], quoted: false);
            Add(match.Value, quoted: true);
            last = match.Index + match.Length;
        }
        Add(protectedPrompt[last..], quoted: false);
        return parts;

        void Add(string text, bool quoted)
        {
            if (text.Length > 0)
            {
                parts.Add((text.Replace(ApostropheMark, '\''), quoted));
            }
        }
    }

    /// <summary>The encoder input for one prompt: prefix, prompt tokens and pad ids. The assistant suffix is left off because it
    /// follows every row the DiT keeps (see <see cref="LongCatImagePromptTokens"/>).</summary>
    public static LongCatImagePromptTokens Build(Qwen3Tokenizer tokenizer, string prompt)
    {
        List<int> prefix = [Qwen3Tokenizer.ImStartId];
        prefix.AddRange(tokenizer.EncodeRaw(SystemPrompt));
        prefix.Add(Qwen3Tokenizer.ImEndId);
        prefix.AddRange(tokenizer.EncodeRaw("\n"));
        prefix.Add(Qwen3Tokenizer.ImStartId);
        prefix.AddRange(tokenizer.EncodeRaw("user\n"));

        List<int> text = [];
        foreach ((string part, bool quoted) in SplitQuotation(prompt))
        {
            if (!quoted)
            {
                text.AddRange(tokenizer.EncodeRaw(part));
                continue;
            }
            foreach (Rune character in part.EnumerateRunes())
            {
                text.AddRange(tokenizer.EncodeRaw(character.ToString()));
            }
        }
        if (text.Count > MaxTokens)
        {
            text.RemoveRange(MaxTokens, text.Count - MaxTokens);
        }

        int validLength = prefix.Count + text.Count;
        int[] ids = new int[prefix.Count + MaxTokens];
        prefix.CopyTo(ids, 0);
        text.CopyTo(ids, prefix.Count);
        Array.Fill(ids, tokenizer.PadTokenId, validLength, ids.Length - validLength);
        return new LongCatImagePromptTokens(ids, validLength, prefix.Count);
    }
}
