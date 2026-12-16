using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>BFL's reference preparation for FLUX.3 (<c>black-forest-labs/flux-3-image-klein</c> bfc8889,
/// <c>src/flux3/pipeline.py</c>). A single reference is kept whole: fitted under 4 megapixels, then mirrored out to a canvas
/// on the 16-pixel token grid, and the output is cropped back to it. Several references are each fitted under 1 megapixel
/// and centre-cropped to the grid. Neither is ever scaled up.</summary>
public static class Flux3References
{
    private const int Grid = 16;
    private const int MinSide = 64;
    private const int MaxSide = 4096;
    private const int SingleMaxPixels = 4 * 1024 * 1024;
    private const int MultipleMaxPixels = 1024 * 1024;

    /// <summary>How far the fitted scale backs off while the rounded-up canvas is still over the pixel cap.</summary>
    private const double CanvasBackoff = 0.995;

    private static readonly ReferenceImagePolicy Policy = new() { MaxReferences = Flux3Config.ReferenceImageLimit, LatentMultiple = Grid };

    /// <summary>The prepared images, and where the original sits inside a lone padded one (null when nothing was padded).</summary>
    public readonly record struct Prepared(IReadOnlyList<ImageData> Images, (int X, int Y, int Width, int Height)? Inset)
    {
        /// <summary>The size to generate a <paramref name="width"/>x<paramref name="height"/> output at, snapped down to the token
        /// grid, and the part of it to keep (null keeps all). An output of exactly the lone reference's size is generated on
        /// that reference's canvas and cut back out of it, so the edit lines up with the reference pixel for pixel.</summary>
        public (int Width, int Height, (int X, int Y, int Width, int Height)? Crop) Canvas(ImageRequest request, int width, int height)
        {
            ArgumentNullException.ThrowIfNull(request);
            if (Repaints(request) && Inset is { } inset && (inset.Width, inset.Height) == (width, height))
                return (Images[0].Width, Images[0].Height, inset);
            return (Math.Max(Grid, width / Grid * Grid), Math.Max(Grid, height / Grid * Grid), null);
        }
    }

    /// <summary>The request's references in <c>&lt;ref_image_N&gt;</c> order: the init image first when it is sent in
    /// <see cref="Img2ImgMode.Reference"/> mode.</summary>
    public static IReadOnlyList<ImageData> Collect(ImageRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return ReferenceImageResolver.Collect(request.Img2Img is { Mode: Img2ImgMode.Reference } init ? init.InitImage : null,
            request.ReferenceImages, Policy, "FLUX.3");
    }

    /// <summary>The size an edit that names none takes, as BFL's does: the first reference's, after preparation. Null without
    /// references, and when a denoised init image or a mask ties the output to its own size.</summary>
    public static (int Width, int Height)? OutputSize(ImageRequest request)
    {
        IReadOnlyList<ImageData> references = Collect(request);
        if (references.Count == 0 || !Repaints(request))
            return null;
        return references.Count == 1 ? Canvas(references[0].Width, references[0].Height).Fit
            : CropSize(FitSize(references[0].Width, references[0].Height));
    }

    /// <summary>Whether the output starts from noise, so nothing but the references gives it a size.</summary>
    private static bool Repaints(ImageRequest request) =>
        (request.Img2Img is null || request.Img2Img.Mode == Img2ImgMode.Reference) && request.Inpaint is null;

    /// <summary>Prepares <paramref name="references"/> in order.</summary>
    public static Prepared Prepare(IReadOnlyList<ImageData> references)
    {
        ArgumentNullException.ThrowIfNull(references);
        if (references.Count != 1)
            return new Prepared([.. references.Select(FitAndCrop)], null);
        (ImageData image, (int X, int Y, int Width, int Height)? inset) = FitAndPad(references[0]);
        return new Prepared([image], inset);
    }

    /// <summary><c>reference_canvas</c>: a lone reference's fitted size, and the canvas it is padded to.</summary>
    public static ((int Width, int Height) Fit, (int Width, int Height) Canvas) Canvas(int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(width, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(height, 1);
        double scale = Math.Min(1.0, Math.Min(Math.Sqrt(SingleMaxPixels / ((double)width * height)), MaxSide / (double)Math.Max(width, height)));
        while (true)
        {
            (int Width, int Height) fit = (Side(width, scale), Side(height, scale));
            (int Width, int Height) canvas = (CanvasSide(fit.Width), CanvasSide(fit.Height));
            if ((long)canvas.Width * canvas.Height <= SingleMaxPixels)
                return (fit, canvas);
            scale *= CanvasBackoff;
        }
    }

    private static int Side(int side, double scale) => Math.Max(1, (int)Math.Round(side * scale, MidpointRounding.ToEven));

    private static int CanvasSide(int side) => Math.Clamp((side + Grid - 1) / Grid * Grid, MinSide, MaxSide);

    /// <summary><c>prepare_reference</c>.</summary>
    private static (ImageData Image, (int X, int Y, int Width, int Height)? Inset) FitAndPad(ImageData source)
    {
        ((int Width, int Height) fit, (int Width, int Height) canvas) = Canvas(source.Width, source.Height);
        ImageData fitted = FeatureImaging.ResizeRgb24LanczosPil(source, fit.Width, fit.Height);
        if (canvas == fit)
            return (fitted, null);
        int left = (canvas.Width - fit.Width) / 2, top = (canvas.Height - fit.Height) / 2;
        // BFL mirrors without the edge pixel only when the image is larger than one token; a smaller one repeats its edge.
        bool repeatEdge = Math.Min(fit.Width, fit.Height) <= Grid;
        return (FeatureImaging.PadRgb24Mirrored(fitted, left, top, canvas.Width, canvas.Height, repeatEdge), (left, top, fit.Width, fit.Height));
    }

    /// <summary><c>prepare_multi_reference</c>.</summary>
    private static ImageData FitAndCrop(ImageData source)
    {
        (int width, int height) = FitSize(source.Width, source.Height);
        (int cropWidth, int cropHeight) = CropSize((width, height));
        if (cropWidth == 0 || cropHeight == 0)
            throw new ArgumentException($"FLUX.3 reference {source.Width}x{source.Height} is too small: each side needs at least {Grid} pixels.", nameof(source));
        ImageData fitted = FeatureImaging.ResizeRgb24LanczosPil(source, width, height);
        return cropWidth == width && cropHeight == height
            ? fitted : FeatureImaging.CropRgb24(fitted, (width - cropWidth) / 2, (height - cropHeight) / 2, cropWidth, cropHeight);
    }

    private static (int Width, int Height) FitSize(int width, int height)
    {
        if ((long)width * height <= MultipleMaxPixels)
            return (width, height);
        double scale = Math.Sqrt(MultipleMaxPixels / ((double)width * height));
        return ((int)(width * scale), (int)(height * scale));
    }

    private static (int Width, int Height) CropSize((int Width, int Height) fitted) => (fitted.Width / Grid * Grid, fitted.Height / Grid * Grid);
}
