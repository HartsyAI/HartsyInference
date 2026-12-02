using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Prompting;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>One FLUX.3 prompt as the text encoder takes it: the chat-templated ids right-padded to a multiple of 80
/// with their emphasis weights, and how many of them are real (the rest are masked padding at RoPE position 1).</summary>
public sealed record Flux3PromptTokens(WeightedTokenSequence Tokens, int ValidLength)
{
    /// <summary>Whether the cond rows need per-token scaling after encoding.</summary>
    public bool IsWeighted => !Tokens.IsUniformlyUnweighted;

    /// <summary>The encoder's padding mask for <see cref="ValidLength"/>.</summary>
    /// <remarks>Padding rows share rotary position 1: ComfyUI a5e95e6 <c>comfy/text_encoders/flux.py:218-222</c>
    /// (<c>Flux3Qwen3VL.forward</c>) passes <c>position_ids = cumsum(mask) − 1</c> masked to 1, and diffusers 0.43.0
    /// <c>modular_pipelines/flux3/encoders.py:279</c> passes <c>arange(L)</c> masked to 1, the same rows for right padding.</remarks>
    public TextEncoderPadding Padding => TextEncoderPadding.MaskDerivedPositions(ValidLength);
}
