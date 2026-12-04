using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.Ming;

/// <summary>The text prompt layout of Ming-Image's text-to-image conditioning: the fixed chat template (no BOS), then the
/// 258-row query block <c>[image_start] + [image_patch]·256 + [image_end]</c> directly after the last real token. Token ids and
/// the template follow upstream <c>processing_bailingmm2.py:355-415</c> and <c>modeling_bailingmm2.py:512-570, 661-667</c>
/// (upstream commit <c>041945f5c36d20cbf0fc6debc0a810a747e19644</c>).</summary>
public static class MingPrompt
{
    /// <summary><c>&lt;image&gt;</c>: opens the query block (upstream <c>image_start_token</c>).</summary>
    public const int ImageStartToken = 157158;

    /// <summary><c>&lt;imagePatch&gt;</c>: each of the 256 query rows carries this id; the learned query tokens replace it.</summary>
    public const int ImagePatchToken = 157157;

    /// <summary><c>&lt;/image&gt;</c>: closes the query block (upstream <c>image_end_token</c>).</summary>
    public const int ImageEndToken = 157159;

    /// <summary>Query rows per prompt: the <c>1 × 256</c> grid of <c>video_rope</c> (<c>gen_grid [1, 2, 512]</c>, scale 2).</summary>
    public const int QueryRows = 256;

    /// <summary>Rows added after the real prompt: the start marker, the query rows and the end marker.</summary>
    public const int BlockRows = QueryRows + 2;

    /// <summary>The system message of the T2I template (upstream <c>processing_bailingmm2.py:355</c>); the newline is a real line feed.</summary>
    public const string SystemText = "你是一个友好的AI助手。\n\ndetailed thinking off";

    /// <summary>The text the tokenizer encodes for <paramref name="prompt"/> (upstream <c>processing_bailingmm2.py:382-413</c>). Its
    /// <c>add_generation_prompt</c> argument is ignored by upstream, so the template always ends with the assistant tag.</summary>
    public static string Render(string prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        return $"<role>SYSTEM</role>{SystemText}<|role_end|><role>HUMAN</role>{prompt}<|role_end|><role>ASSISTANT</role>";
    }

    /// <summary>The full id sequence of <paramref name="prompt"/>: the templated real ids, then the query block.</summary>
    public static int[] Build(ILlmTokenizer tokenizer, string prompt)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        return WithQueryBlock(tokenizer.Encode(Render(prompt), addSpecial: true));
    }

    /// <summary>Appends the query block to <paramref name="realIds"/>. The result is the sequence the text decoder runs on.</summary>
    public static int[] WithQueryBlock(ReadOnlySpan<int> realIds)
    {
        int[] ids = new int[realIds.Length + BlockRows];
        realIds.CopyTo(ids);
        ids[realIds.Length] = ImageStartToken;
        for (int i = 0; i < QueryRows; i++) ids[realIds.Length + 1 + i] = ImagePatchToken;
        ids[^1] = ImageEndToken;
        return ids;
    }

    /// <summary>The number of real prompt-and-template rows: the rows before the start marker.</summary>
    /// <exception cref="ArgumentException">The sequence holds no query block.</exception>
    public static int RealLength(ReadOnlySpan<int> ids)
    {
        int start = ids.IndexOf(ImageStartToken);
        if (start < 0) throw new ArgumentException("The sequence has no image start marker; build it with MingPrompt.Build.", nameof(ids));
        return start;
    }
}
