using HartsyInference.Diffusion.Models.TextEncoders;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>One LongCat-Image prompt as its text encoder takes it: the templated prefix, the prompt tokens and the padding that
/// fills the prompt to <see cref="LongCatImagePipeline.TextTokens"/> rows. The assistant suffix is left off: it sits after every
/// row the DiT keeps, and the encoder is causal, so it cannot change them.</summary>
/// <param name="TokenIds">Prefix, then prompt, then pad ids.</param>
/// <param name="ValidLength">Prefix plus prompt tokens; the rest of <paramref name="TokenIds"/> is masked padding.</param>
/// <param name="DropIndex">Leading rows (the prefix) whose hidden states are discarded.</param>
public sealed record LongCatImagePromptTokens(int[] TokenIds, int ValidLength, int DropIndex)
{
    /// <summary>Padding rows take rotary position 1 and no token attends them: transformers' Qwen2.5-VL derives positions from the
    /// attention mask (<c>cumsum − 1</c>, 1 on padding) that diffusers' <c>LongCatImagePipeline</c> passes.</summary>
    public TextEncoderPadding Padding => TextEncoderPadding.MaskDerivedPositions(ValidLength);
}
