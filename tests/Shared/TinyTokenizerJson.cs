using System.Text.Json;

namespace HartsyInference.Tests.Shared;

/// <summary>A Hugging Face <c>tokenizer.json</c> with one token for each byte, then the given special tokens. The
/// loader refuses a file without merges, so there is one that no test text uses.</summary>
internal static class TinyTokenizerJson
{
    /// <summary>The ids of the bytes; the first special token has this id.</summary>
    public const int Bytes = 256;

    public static byte[] Build(IEnumerable<string> specials)
    {
        // Byte-level BPE writes a byte that is no printable character as the next one from U+0100 on.
        Dictionary<string, int> vocab = [];
        int moved = 0;
        for (int b = 0; b < Bytes; b++)
        {
            bool printable = b is (>= '!' and <= '~') or (>= 0xA1 and <= 0xAC) or (>= 0xAE and <= 0xFF);
            vocab[((char)(printable ? b : 256 + moved++)).ToString()] = b;
        }
        return JsonSerializer.SerializeToUtf8Bytes(new
        {
            model = new { type = "BPE", vocab, merges = (string[])["~ ~"] },
            added_tokens = specials.Select((content, i) => new { id = Bytes + i, content, special = true }),
        });
    }
}
