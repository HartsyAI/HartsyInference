namespace HartsyInference.LLM.Qwen4;

/// <summary>The rotary phase of a Qwen4 token. Text tokens rotate by their index; an image's placeholder run rotates each
/// frequency pair by the axis the interleaved M-RoPE layout gives it (port of <c>Qwen4MoeTextRotaryEmbedding.recomposition_frequencies</c>).</summary>
internal static class Qwen4Rope
{
    /// <summary>The axis (0 temporal, 1 height, 2 width) that rotary pair <paramref name="j"/> reads under the interleaved layout.
    /// Height takes the pairs <c>j ≡ 1 (mod 3)</c> below <c>3 · section[1]</c>, width the pairs <c>j ≡ 2 (mod 3)</c> below <c>3 · section[2]</c>.</summary>
    internal static int Axis(int[] section, int j)
    {
        if (section.Length != 3) return 0;
        if (j % 3 == 1 && j < 3 * section[1]) return 1;
        if (j % 3 == 2 && j < 3 * section[2]) return 2;
        return 0;
    }

    /// <summary>The position token <paramref name="t"/> rotates pair <paramref name="j"/> by: the text index when <paramref name="positions"/> is null,
    /// else the axis-major entry for that axis (<c>[3 · T]</c>, temporal then height then width).</summary>
    internal static float Phase(int[]? positions, int T, int[] section, int t, int j)
    {
        if (positions is null) return t;
        return positions[Axis(section, j) * T + t];
    }
}
