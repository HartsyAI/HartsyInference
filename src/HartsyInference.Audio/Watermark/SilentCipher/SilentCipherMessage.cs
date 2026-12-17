namespace HartsyInference.Audio.Watermark.SilentCipher;

/// <summary>How a payload becomes the symbol row SilentCipher repeats along time, and back: bytes are cut into 2-bit symbols (most significant first),
/// each is shifted up by one so that 0 is free for the terminator, and the terminator closes the row. The row is repeated for the whole clip; a reader finds
/// the terminator and rotates the row so that the payload starts again at its first symbol.</summary>
public static class SilentCipherMessage
{
    /// <summary>The row of <paramref name="payload"/>: <c>4 · payload.Length + 1</c> symbols, the last one 0.</summary>
    public static int[] Encode(ReadOnlySpan<byte> payload)
    {
        int[] row = new int[payload.Length * 4 + 1];
        for (int i = 0; i < payload.Length; i++)
            for (int k = 0; k < 4; k++)
                row[i * 4 + k] = ((payload[i] >> (6 - 2 * k)) & 3) + 1;
        return row;
    }

    /// <summary>The symbol of frame <paramref name="frame"/> when <paramref name="row"/> is repeated from frame 0.</summary>
    public static int SymbolAt(ReadOnlySpan<int> row, int frame) => row[frame % row.Length];

    /// <summary>The payload read from one row of symbols as found in audio (the mode over its repetitions): the row is rotated at its first terminator and
    /// the symbols are packed back into bytes. Returns null when the row holds no terminator, or a symbol outside 0-4.</summary>
    public static byte[]? Decode(ReadOnlySpan<int> modeRow)
    {
        int end = modeRow.IndexOf(0);
        if (end < 0) return null;
        int n = modeRow.Length;
        // Upstream keeps the first n-1 symbols when the terminator is last, and otherwise the symbols after it followed by those before it.
        int[] symbols = new int[n - 1];
        if (end == n - 1)
            modeRow[..(n - 1)].CopyTo(symbols);
        else
        {
            modeRow[(end + 1)..].CopyTo(symbols);
            modeRow[..end].CopyTo(symbols.AsSpan(n - 1 - end));
        }

        byte[] bytes = new byte[symbols.Length / 4];
        for (int i = 0; i < bytes.Length * 4; i++)
        {
            int bits = symbols[i] - 1;
            if (bits is < 0 or > 3) return null;
            bytes[i / 4] |= (byte)(bits << (6 - 2 * (i % 4)));
        }

        return bytes;
    }
}
