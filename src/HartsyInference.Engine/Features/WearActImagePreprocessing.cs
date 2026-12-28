using HartsyInference.Core.Imaging;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features;

/// <summary>Pillow bilinear conditioning for the WearAct release's source frames and garment images.</summary>
internal static class WearActImagePreprocessing
{
    /// <summary>Fill the output frame by fitting a centered, possibly fractional source crop.</summary>
    internal static byte[] FitDriver(ImageData image, int width, int height)
    {
        if (image.Width == width && image.Height == height) return image.Rgb;
        double targetAspect = (double)width / height;
        double cropWidth = Math.Min(image.Width, image.Height * targetAspect);
        double cropHeight = Math.Min(image.Height, image.Width / targetAspect);
        double left = (image.Width - cropWidth) / 2;
        double top = (image.Height - cropHeight) / 2;
        byte[] result = new byte[checked(width * height * 3)];
        Resample.BilinearPil8(image.Rgb, image.Width, image.Height, 3, result, width, height,
            ((float)left, (float)top, (float)(left + cropWidth), (float)(top + cropHeight)));
        return result;
    }

    /// <summary>Contain the complete garment with the black padding seen at training time.</summary>
    internal static byte[] PadGarment(ImageData image, int width, int height)
    {
        if (image.Width == width && image.Height == height) return image.Rgb;
        double sourceAspect = (double)image.Width / image.Height;
        int fittedWidth = width;
        int fittedHeight = height;
        if (sourceAspect > (double)width / height)
            fittedHeight = Math.Max(1, (int)Math.Round(width / sourceAspect));
        else
            fittedWidth = Math.Max(1, (int)Math.Round(height * sourceAspect));
        byte[] fitted = new byte[checked(fittedWidth * fittedHeight * 3)];
        Resample.BilinearPil8(image.Rgb, image.Width, image.Height, 3, fitted, fittedWidth, fittedHeight);
        if (fittedWidth == width && fittedHeight == height) return fitted;

        byte[] result = new byte[checked(width * height * 3)];
        int left = (int)Math.Round((width - fittedWidth) * 0.5);
        int top = (int)Math.Round((height - fittedHeight) * 0.5);
        for (int row = 0; row < fittedHeight; row++)
        {
            fitted.AsSpan(row * fittedWidth * 3, fittedWidth * 3)
                .CopyTo(result.AsSpan(((top + row) * width + left) * 3));
        }
        return result;
    }
}
