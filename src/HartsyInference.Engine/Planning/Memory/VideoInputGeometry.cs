namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Image-to-video source dimensions. Width and height in the estimate remain the requested model grid.</summary>
public sealed record VideoInputGeometry
{
    /// <summary>Source image width in pixels.</summary>
    public int Width { get; }

    /// <summary>Source image height in pixels.</summary>
    public int Height { get; }

    /// <summary>Resolution policy from the video request. Null preserves the image aspect within the model pixel budget.</summary>
    public string? Resolution { get; }

    /// <summary>Describe an initial frame without allocating or decoding it.</summary>
    public VideoInputGeometry(int width, int height, string? resolution = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        Width = width;
        Height = height;
        Resolution = resolution;
    }

    /// <summary>Shared CLI and HTTP handling for optional source dimensions.</summary>
    public static VideoInputGeometry? Create(Modality modality, int? width, int? height, string? resolution)
    {
        if (width is null && height is null && resolution is null) return null;
        if (modality != Modality.Video || width is not > 0 || height is not > 0)
            throw new ArgumentException("An initial frame requires a video preview and both positive initial image dimensions.");
        return new VideoInputGeometry(width.Value, height.Value, resolution);
    }

    internal static VideoInputGeometry? From(Requests.VideoRequest? request) =>
        request?.InitImage is { } image ? new VideoInputGeometry(image.Width, image.Height, request.VideoResolution) : null;
}
