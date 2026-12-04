using System.Globalization;
using System.Numerics;
using System.Text;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>The text of a Qwen3-VL chat turn with its vision placeholders already expanded, as the checkpoint's chat template followed
/// by <c>Qwen3VLProcessor</c> writes it: an image is <c>&lt;|vision_start|&gt;</c>, one <c>&lt;|image_pad|&gt;</c> per merged token and
/// <c>&lt;|vision_end|&gt;</c>; a video is one such block per temporal patch, each led by its <c>&lt;{t:.1f} seconds&gt;</c> timestamp
/// and filled with <c>&lt;|video_pad|&gt;</c>.</summary>
public static class Qwen3VlPrompt
{
    public const string VisionStart = "<|vision_start|>";
    public const string VisionEnd = "<|vision_end|>";
    public const string ImagePad = "<|image_pad|>";
    public const string VideoPad = "<|video_pad|>";

    /// <summary>One image's expanded block.</summary>
    public static string Image(int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokens);
        return Block(new StringBuilder(), ImagePad, tokens).ToString();
    }

    /// <summary>A video's expanded blocks: block <c>i</c> holds <paramref name="tokensPerBlock"/> placeholders and is led by
    /// <paramref name="timestamps"/>[i] seconds (the mean time of the frames in that temporal patch).</summary>
    public static string Video(int tokensPerBlock, IReadOnlyList<double> timestamps)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokensPerBlock);
        ArgumentNullException.ThrowIfNull(timestamps);
        StringBuilder sb = new();
        foreach (double t in timestamps)
        {
            sb.Append('<').Append(FormatTenths(t)).Append(" seconds>");
            Block(sb, VideoPad, tokensPerBlock);
        }
        return sb.ToString();
    }

    /// <summary>Python's <c>f"{t:.1f}"</c>: the exact binary value rounded to tenths, an exact tie (<c>n.25</c>, <c>n.75</c>) to the even
    /// digit.</summary>
    internal static string FormatTenths(double t)
    {
        if (!double.IsFinite(t)) throw new ArgumentOutOfRangeException(nameof(t), t, "A timestamp must be finite.");
        long bits = BitConverter.DoubleToInt64Bits(Math.Abs(t));
        int exponent = (int)((bits >> 52) & 0x7FF);
        long fraction = bits & 0xFFFFFFFFFFFFFL;
        BigInteger mantissa = exponent == 0 ? fraction : fraction | (1L << 52);
        int shift = (exponent == 0 ? 1 : exponent) - 1075;   // |t| = mantissa · 2^shift
        BigInteger tenths;
        if (shift >= 0)
        {
            tenths = mantissa * 10 << shift;
        }
        else
        {
            BigInteger denominator = BigInteger.One << -shift;
            tenths = BigInteger.DivRem(mantissa * 10, denominator, out BigInteger remainder);
            int half = (remainder * 2).CompareTo(denominator);
            if (half > 0 || (half == 0 && !tenths.IsEven)) tenths += 1;
        }
        string sign = t < 0 && !tenths.IsZero ? "-" : "";
        BigInteger whole = BigInteger.DivRem(tenths, 10, out BigInteger digit);
        return string.Create(CultureInfo.InvariantCulture, $"{sign}{whole}.{digit}");
    }

    /// <summary>The timestamps of a video's temporal patches, as <c>Qwen3VLProcessor._calculate_timestamps</c> computes them: the frame
    /// indices padded to a multiple of <paramref name="temporalPatch"/> by repeating the last, divided by <paramref name="fps"/>, then the
    /// mean of each patch's first and last frame.</summary>
    public static double[] Timestamps(IReadOnlyList<int> frameIndices, double fps, int temporalPatch)
    {
        ArgumentNullException.ThrowIfNull(frameIndices);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(temporalPatch);
        if (frameIndices.Count == 0) throw new ArgumentException("A video needs at least one frame.", nameof(frameIndices));
        if (!(fps > 0)) throw new ArgumentOutOfRangeException(nameof(fps), fps, "The frame rate must be positive.");
        int blocks = (frameIndices.Count + temporalPatch - 1) / temporalPatch;
        double[] result = new double[blocks];
        for (int b = 0; b < blocks; b++)
        {
            int first = frameIndices[b * temporalPatch];
            int last = frameIndices[Math.Min(frameIndices.Count - 1, b * temporalPatch + temporalPatch - 1)];
            result[b] = (first / fps + last / fps) / 2;
        }
        return result;
    }

    /// <summary>A single user turn followed by the assistant header, with an optional system turn first. <paramref name="userContent"/>
    /// is the turn's text with any blocks from <see cref="Image"/> and <see cref="Video"/> already in place.</summary>
    public static string UserTurn(string userContent, string? system = null)
    {
        ArgumentNullException.ThrowIfNull(userContent);
        StringBuilder sb = new();
        if (system is not null) sb.Append("<|im_start|>system\n").Append(system).Append("<|im_end|>\n");
        return sb.Append("<|im_start|>user\n").Append(userContent).Append("<|im_end|>\n<|im_start|>assistant\n").ToString();
    }

    private static StringBuilder Block(StringBuilder sb, string pad, int tokens)
    {
        sb.Append(VisionStart);
        for (int i = 0; i < tokens; i++) sb.Append(pad);
        return sb.Append(VisionEnd);
    }
}
