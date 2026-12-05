using HartsyInference.Core.Rope;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The rotary phase of a Qwen4 token. Text tokens rotate by their index; an image's placeholder run rotates each frequency pair by the
/// axis the interleaved M-RoPE layout gives it (the pair map is <see cref="MRopePairAxes"/>, as the reference's <c>recomposition_frequencies</c>).</summary>
internal static class Qwen4Rope
{
    /// <summary>The axis (0 temporal, 1 height, 2 width) of each of <paramref name="pairs"/> rotary pairs. An empty section is text RoPE: every pair temporal.</summary>
    internal static byte[] Axes(int[] section, int pairs)
    {
        if (section.Length == 0) return new byte[pairs];
        return MRopePairAxes.Build(section, pairs, MRopeLayout.Interleaved);
    }

    /// <summary>The position token <paramref name="t"/> rotates pair <paramref name="j"/> by: the text index when <paramref name="positions"/> is null,
    /// else the axis-major entry for pair <paramref name="j"/>'s axis (<c>[3 · T]</c>, temporal then height then width).</summary>
    internal static float Phase(int[]? positions, int T, byte[] axes, int t, int j)
    {
        if (positions is null) return t;
        return positions[axes[j] * T + t];
    }
}
