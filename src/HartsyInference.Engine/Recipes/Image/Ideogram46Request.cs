using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>The image sizes of one Ideogram 4.6 request, by the rules of <c>pipeline_ideogram4_6.py</c>: sides of 256 to 8192 pixels, at
/// most 4096 x 4096 pixels in all and an aspect ratio of at most 6:1, outputs on a 16-pixel grid and references on a 32-pixel one.</summary>
public static class Ideogram46Request
{
    private const int OutputGrid = 16, ReferenceGrid = 32;
    private const int MinSide = 256, MaxSide = 8192, MaxPixels = 4096 * 4096, MaxAspect = 6;

    /// <summary>The most references any request can hold: the token budget in images of the smallest size.</summary>
    public static int MaxReferences { get; } = Ideogram4Config.V46.MaxReferenceTokens / (MinSide / ReferenceGrid * (MinSide / ReferenceGrid));

    /// <summary>The count alone; <see cref="Ideogram46Request"/> sizes the images itself.</summary>
    public static ReferenceImagePolicy ReferencePolicy { get; } = new()
    {
        MaxReferences = MaxReferences,
        LatentMultiple = ReferenceGrid,
        Overflow = ReferenceOverflow.Refuse,
    };

    /// <summary>The references in prompt order ("image 1", "image 2"): the init image first, then the reference images.</summary>
    public static IReadOnlyList<ImageData> References(ImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return ReferenceImageResolver.Collect(request.Img2Img?.InitImage, request.ReferenceImages, ReferencePolicy, "Ideogram 4.6");
    }

    /// <summary>Settings the request names and 4.6 has no use for, as one log line each. They are ignored, not refused, as Ideogram 4 treats them: clients send
    /// a CFG scale and a negative prompt with every request.</summary>
    public static IReadOnlyList<string> Ignored(ImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        List<string> notes = [];
        if (request.CfgScale is float cfg && Math.Abs(cfg - 1f) > 1e-6f) notes.Add($"CFG {cfg} is ignored: Ideogram 4.6 dev runs without guidance.");
        if (!string.IsNullOrWhiteSpace(request.NegativePrompt)) notes.Add("Negative prompt is ignored: Ideogram 4.6 dev has no negative branch.");
        return notes;
    }

    /// <summary>Refuses region tags beside reference images, before anything is encoded: the two cannot share one sequence layout.</summary>
    public static void RequireNoRegionsWithReferences(string prompt, int references)
    {
        if (references > 0 && RegionalPromptResolver.HasRegionParts(prompt))
            throw new NotSupportedException("Regional prompting and reference images cannot be combined on Ideogram 4.6. Drop the region tags or the images.");
    }

    /// <summary>The size to generate at. An output as large as the first reference is generated on that reference's token grid, so the edit
    /// lines up with it, and is resized to the exact size afterwards; any other size is floored to the output grid.</summary>
    public static (int Width, int Height) OutputSize(int width, int height, ImageData? firstReference)
    {
        (int w, int h) = firstReference is not null && firstReference.Width == width && firstReference.Height == height
            ? ReferenceSize(width, height) : (width / OutputGrid * OutputGrid, height / OutputGrid * OutputGrid);
        RequireSupported("The output image", w, h);
        return (w, h);
    }

    /// <summary>A reference's size on its token grid: shrunk to 4096 x 4096 pixels when larger, then each side floored to 32.</summary>
    public static (int Width, int Height) ReferenceSize(int width, int height)
    {
        double scale = Math.Min(1.0, Math.Sqrt(MaxPixels / ((double)width * height)));
        return (Math.Max(ReferenceGrid, (int)(width * scale) / ReferenceGrid * ReferenceGrid),
            Math.Max(ReferenceGrid, (int)(height * scale) / ReferenceGrid * ReferenceGrid));
    }

    /// <summary>Each reference as the VAE reads it, <c>[1, 3, H, W]</c> in [-1, 1], resized with PIL's bicubic where its size is off the
    /// grid. The caller disposes them.</summary>
    public static Tensor[] ToVaeInputs(IReadOnlyList<ImageData> references)
    {
        ArgumentNullException.ThrowIfNull(references);
        (int Width, int Height)[] sizes = new (int, int)[references.Count];
        for (int i = 0; i < sizes.Length; i++)
        {
            sizes[i] = ReferenceSize(references[i].Width, references[i].Height);
            RequireSupported($"Reference image {i + 1} ({references[i].Width}x{references[i].Height} before resizing)", sizes[i].Width, sizes[i].Height);
        }
        int tokens = sizes.Sum(size => size.Width / ReferenceGrid * (size.Height / ReferenceGrid));
        if (tokens > Ideogram4Config.V46.MaxReferenceTokens)
        {
            throw new ArgumentException($"The {sizes.Length} reference images need {tokens} tokens (one per 32x32 pixels); Ideogram 4.6 takes "
                + $"at most {Ideogram4Config.V46.MaxReferenceTokens}. Send fewer or smaller images.");
        }
        Tensor[] inputs = new Tensor[sizes.Length];
        try
        {
            for (int i = 0; i < sizes.Length; i++)
            {
                (int width, int height) = sizes[i];
                bool resize = width != references[i].Width || height != references[i].Height;
                if (resize) Logs.Info($"[Ideogram4] Reference image {i + 1} resized {references[i].Width}x{references[i].Height} -> {width}x{height}.");
                inputs[i] = FeatureImaging.RgbToTensorMinusOneOne(
                    resize ? FeatureImaging.ResizeRgb24BicubicPil(references[i], width, height) : references[i].Rgb, width, height);
            }
        }
        catch
        {
            foreach (Tensor? input in inputs) input?.Dispose();
            throw;
        }
        return inputs;
    }

    private static void RequireSupported(string what, int width, int height)
    {
        if (Math.Min(width, height) >= MinSide && Math.Max(width, height) <= MaxSide && (long)width * height <= MaxPixels
            && Math.Max(width, height) <= MaxAspect * Math.Min(width, height))
        {
            return;
        }
        throw new ArgumentException($"{what} is {width}x{height}; Ideogram 4.6 takes sides of {MinSide} to {MaxSide} pixels, at most {MaxPixels} "
            + $"pixels in all and an aspect ratio of at most {MaxAspect}:1.");
    }
}
