using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>What the RGBA-output recipes (Ming-Image's single RGBA image, Qwen-Image-Layered's layers) share: splitting an interleaved RGBA buffer into
/// the engine's RGB and alpha planes, and the by-name refusal every one of them throws for a field it does not apply.</summary>
internal static class RgbaRecipeSupport
{
    /// <summary>Splits an interleaved RGBA buffer into its RGB and alpha planes.</summary>
    internal static (byte[] Rgb, byte[] Alpha) SplitRgba(byte[] rgba)
    {
        int count = rgba.Length / 4;
        byte[] rgb = new byte[count * 3];
        byte[] alpha = new byte[count];
        for (int i = 0; i < count; i++)
        {
            rgb[i * 3] = rgba[i * 4];
            rgb[i * 3 + 1] = rgba[i * 4 + 1];
            rgb[i * 3 + 2] = rgba[i * 4 + 2];
            alpha[i] = rgba[i * 4 + 3];
        }
        return (rgb, alpha);
    }

    /// <summary>The refusal for a request field <paramref name="family"/>'s pipeline does not apply, naming the field.</summary>
    internal static NotSupportedException Refuse(string family, string field, string what) =>
        new($"{family} does not support {what} ({field}). Remove it, or use a build and feature that implements it.");
}
