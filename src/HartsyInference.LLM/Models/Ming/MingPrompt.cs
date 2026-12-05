using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.Ming;

/// <summary>The three special token ids of the query block. <see cref="Real"/> holds Ming-Image-0.2's values; the tiny upstream fixtures
/// use their own (<c>image_start_token</c> 101, <c>image_patch_token</c> 100, <c>image_end_token</c> 102), so the encoder takes them as a value.</summary>
/// <param name="ImageStart">Opens the query block (upstream <c>image_start_token</c>, <c>&lt;image&gt;</c>).</param>
/// <param name="ImagePatch">Each query row carries this id; the learned query tokens replace it (<c>&lt;imagePatch&gt;</c>).</param>
/// <param name="ImageEnd">Closes the query block (upstream <c>image_end_token</c>, <c>&lt;/image&gt;</c>).</param>
public sealed record MingTokens(int ImageStart, int ImagePatch, int ImageEnd)
{
    /// <summary>Ming-Image-0.2's token ids (<c>modeling_bailingmm2.py:665-666</c>: patch 157157, start = patch + 1, end = patch + 2).</summary>
    public static MingTokens Real { get; } = new(157158, 157157, 157159);
}

/// <summary>The text prompt layout of Ming-Image's text-to-image conditioning: the fixed chat template (no BOS), then the
/// 258-row query block <c>[image_start] + [image_patch]·256 + [image_end]</c> directly after the last real token. Token ids and
/// the template follow upstream <c>processing_bailingmm2.py:355-415</c> and <c>modeling_bailingmm2.py:512-570, 661-667</c>
/// (upstream commit <c>041945f5c36d20cbf0fc6debc0a810a747e19644</c>).</summary>
public static class MingPrompt
{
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
    /// <exception cref="NotSupportedException">The prompt contains a query-block marker (<c>&lt;image&gt;</c>, <c>&lt;/image&gt;</c> or
    /// <c>&lt;imagePatch&gt;</c>). Typed in the prompt, those strings would become special ids and misplace the query block, so they are refused by name.</exception>
    public static int[] Build(ILlmTokenizer tokenizer, string prompt)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(prompt);
        foreach (string marker in new[] { "<image>", "</image>", "<imagePatch>" })
        {
            if (prompt.Contains(marker, StringComparison.Ordinal))
                throw new NotSupportedException($"The Ming-Image prompt contains '{marker}', a query-block marker; the engine builds the query block itself.");
        }
        return WithQueryBlock(tokenizer.Encode(Render(prompt), addSpecial: true), MingTokens.Real);
    }

    /// <summary>Appends the query block to <paramref name="realIds"/>. The result is the sequence the text decoder runs on.</summary>
    public static int[] WithQueryBlock(ReadOnlySpan<int> realIds, MingTokens tokens)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        // A query-block id in the real ids (however the tokenizer produced it) would misplace the block: refused by id, not only by text.
        foreach (int id in realIds)
        {
            if (id == tokens.ImageStart || id == tokens.ImagePatch || id == tokens.ImageEnd)
                throw new NotSupportedException($"The real prompt ids contain query-block token {id}; the block is built by the engine only.");
        }
        int[] ids = new int[realIds.Length + BlockRows];
        realIds.CopyTo(ids);
        ids[realIds.Length] = tokens.ImageStart;
        for (int i = 0; i < QueryRows; i++) ids[realIds.Length + 1 + i] = tokens.ImagePatch;
        ids[^1] = tokens.ImageEnd;
        return ids;
    }

    /// <summary>The number of real prompt-and-template rows: the rows before the start marker.</summary>
    /// <exception cref="ArgumentException">The sequence holds no query block.</exception>
    public static int RealLength(ReadOnlySpan<int> ids, MingTokens tokens)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        int start = ids.IndexOf(tokens.ImageStart);
        if (start < 0) throw new ArgumentException("The sequence has no image start marker; build it with MingPrompt.Build.", nameof(ids));
        return start;
    }
}
