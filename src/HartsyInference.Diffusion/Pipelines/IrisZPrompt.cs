using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Prompting;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>A tokenized Iris-Z prompt.</summary>
/// <param name="Tokens">Token ids, right-padded when <paramref name="ValidLength"/> is set.</param>
/// <param name="ValidLength">Real tokens before the padding, which the encoder then masks as transformers does; 0 for
/// an unpadded prompt.</param>
/// <param name="Weights">Per-token emphasis weights, or null for an unweighted prompt.</param>
public sealed record IrisZPrompt(int[] Tokens, int ValidLength = 0, WeightedTokenSequence? Weights = null)
{
    /// <summary>The encoder's padding mask for <see cref="ValidLength"/>, or null for an unpadded prompt.</summary>
    /// <remarks>Padding rows keep their own rotary index. Both references call Qwen3 with an attention mask and no
    /// <c>position_ids</c> (Iris-Z: iris-z-sdk 6c8925f <c>iris_z/model/text_encoder.py:387-392</c>; FLUX.2 Klein edit: diffusers
    /// 0.39.0 <c>pipelines/flux2/pipeline_flux2_klein.py:248-253</c>). Both pin transformers 4.57.6, whose
    /// <c>models/qwen3/modeling_qwen3.py:376-383</c> then counts positions from 0 over the whole padded row. diffusers 0.43.0
    /// (<c>:249-254</c>) with transformers 5.25.0 (<c>:380-383</c>) gives the same.</remarks>
    public TextEncoderPadding? Padding => ValidLength > 0 ? TextEncoderPadding.SequentialPositions(ValidLength) : null;
}
