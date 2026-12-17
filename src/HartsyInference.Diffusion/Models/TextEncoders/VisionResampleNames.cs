namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>Reads the <c>resample</c> number of a Hugging Face <c>preprocessor_config.json</c> (PIL's <c>Image.Resampling</c> values).</summary>
public static class VisionResampleNames
{
    /// <summary>The filter for a checkpoint's <c>resample</c> value. An absent value is PIL BICUBIC, 3: the default of the Hugging Face
    /// <c>Qwen2VLImageProcessor</c>, fast and slow (transformers' <c>image_processing_qwen2_vl.py</c>,
    /// <c>resample = PILImageResampling.BICUBIC</c>).</summary>
    /// <exception cref="InvalidDataException">The value names a filter this processor does not have.</exception>
    public static VisionResample FromHuggingFace(long? value) => value switch
    {
        null or 3 => VisionResample.BicubicPil8,
        _ => throw new InvalidDataException(
            $"The processor config asks for resample {value} (PIL: 0 nearest, 1 lanczos, 2 bilinear, 4 box, 5 hamming); " +
            "only 3, bicubic, is implemented."),
    };
}
