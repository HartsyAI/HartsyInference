namespace HartsyInference.Core.Backends.Layout;

/// <summary>What <see cref="IBackend.GridSample2D"/> reads outside the input.</summary>
public enum GridSamplePadding
{
    /// <summary>Zero, corner by corner: a sample across the border fades out, as in PyTorch <c>zeros</c> and torchvision <c>deform_conv2d</c>.</summary>
    Zeros,

    /// <summary>The nearest edge pixel: the position is clamped onto the input first, as in PyTorch <c>border</c>.</summary>
    Border,
}
