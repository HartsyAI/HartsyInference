using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Models.MusicCoca;

/// <summary>MusicCoCa's text front end (<c>magenta_rt/musiccoca.py</c> <c>_embed_batch_text</c>): the prompt is
/// lowercased as Python's <c>str.lower()</c> and tokenized by the shipped SentencePiece unigram model, truncated to 127
/// pieces, and prefixed with the start id 1. The graph takes 128 ids padded with 0 plus a float padding mask; the
/// engine encoder reads only the real ids, which gives the same embedding because padded keys never receive
/// attention.</summary>
public sealed class MusicCocaTokenizer
{
    /// <summary>The fixed sequence length of the exported text graph.</summary>
    public const int MaxLength = 128;

    /// <summary>The start id prepended to every prompt.</summary>
    public const int StartId = 1;

    private readonly SentencePieceByteFallbackTokenizer _tokenizer;

    /// <summary>Loads the SentencePiece model (<c>resources/musiccoca/spm.model</c>).</summary>
    public MusicCocaTokenizer(string spmModelPath)
    {
        _tokenizer = SentencePieceByteFallbackTokenizer.Load(spmModelPath);
    }

    /// <summary>The start id followed by the prompt's pieces, at most <see cref="MaxLength"/> ids.</summary>
    public int[] Encode(string prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        IReadOnlyList<int> pieces = _tokenizer.EncodeToIds(PythonCase.Lower(prompt));
        int count = Math.Min(pieces.Count, MaxLength - 1);
        int[] ids = new int[count + 1];
        ids[0] = StartId;
        for (int i = 0; i < count; i++)
        {
            ids[i + 1] = pieces[i];
        }
        return ids;
    }
}
