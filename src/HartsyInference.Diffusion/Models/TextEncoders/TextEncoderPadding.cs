namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>How a single right-padded prompt runs through a causal text encoder: no token attends to a padding key, and the
/// padding rows take the rotary positions the model's reference gives them.</summary>
/// <remarks>The padding rows' outputs are still produced, for consumers whose transformer attends to them without a text mask
/// (FLUX.2 Klein, FLUX.3). The two conventions give different padding rows, so each caller names its reference's.</remarks>
/// <param name="ValidLength">Real tokens before the padding; at least 1.</param>
/// <param name="PaddedPosition">Rotary position every padding row uses, or <see cref="OwnIndex"/>.</param>
public readonly record struct TextEncoderPadding(int ValidLength, int PaddedPosition)
{
    /// <summary>The <see cref="PaddedPosition"/> that leaves each padding row at its own index.</summary>
    public const int OwnIndex = -1;

    /// <summary>Positions <c>0 … length − 1</c>, padding included: a transformers decoder given an attention mask and no <c>position_ids</c>.</summary>
    public static TextEncoderPadding SequentialPositions(int validLength) => new(validLength, OwnIndex);

    /// <summary>Positions <c>cumsum(mask) − 1</c>, masked to 1 on padding: what Qwen3-VL's <c>get_rope_index</c> derives from the mask.</summary>
    public static TextEncoderPadding MaskDerivedPositions(int validLength) => new(validLength, 1);

    /// <summary>The same layout as <see cref="MaskDerivedPositions"/>.</summary>
    [Obsolete("Name the convention the model's reference uses: SequentialPositions or MaskDerivedPositions.")]
    public static TextEncoderPadding Transformers(int validLength) => MaskDerivedPositions(validLength);

    /// <summary>Rotary position of row <paramref name="row"/>.</summary>
    public int PositionOf(int row) => row < ValidLength || PaddedPosition == OwnIndex ? row : PaddedPosition;
}
