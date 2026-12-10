namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>The size a BiRefNet checkpoint sees its image at, which is the size it was trained at: one fixed size, or for the checkpoints trained on
/// arbitrary shapes the image's own size. Every side is a multiple of 32, because the decoder cuts the image into 32 × 32 tiles per deepest cell.</summary>
public readonly record struct BiRefNetInputSize
{
    private const int Multiple = 32;

    private readonly int _width, _height;   // the fixed size, or the range of a native side

    private BiRefNetInputSize(int width, int height, bool native)
    {
        _width = width;
        _height = height;
        IsNative = native;
    }

    /// <summary>1024 × 1024, the upstream default.</summary>
    public static BiRefNetInputSize Default { get; } = Fixed(1024, 1024);

    /// <summary>The arbitrary-shape checkpoints: the image's own size within the 256 to 2304 range they were trained on.</summary>
    public static BiRefNetInputSize Native { get; } = new(256, 2304, native: true);

    /// <summary>Whether the network input follows the image.</summary>
    public bool IsNative { get; }

    /// <summary>Every image is resized to <paramref name="width"/> × <paramref name="height"/>.</summary>
    public static BiRefNetInputSize Fixed(int width, int height)
    {
        if (width <= 0 || height <= 0 || width % Multiple != 0 || height % Multiple != 0)
            throw new ArgumentException($"A BiRefNet input needs positive sides divisible by {Multiple}; got {width}x{height}.", nameof(width));
        return new BiRefNetInputSize(width, height, native: false);
    }

    /// <summary>The network input for a <paramref name="width"/> × <paramref name="height"/> image. A native input keeps the aspect ratio, scaled only when a
    /// side leaves the trained range, then rounds each side to the nearest multiple of 32.</summary>
    public (int Width, int Height) For(int width, int height)
    {
        if (!IsNative) return (_width, _height);
        int shortest = _width, longest = _height;
        double scale = Math.Max(1.0, (double)shortest / Math.Min(width, height));
        scale = Math.Min(scale, (double)longest / Math.Max(width, height));
        return (Side(width * scale), Side(height * scale));

        int Side(double side) => Math.Clamp((int)Math.Round(side / Multiple) * Multiple, shortest, longest);
    }
}
