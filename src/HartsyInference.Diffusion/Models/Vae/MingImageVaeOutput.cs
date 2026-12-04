namespace HartsyInference.Diffusion.Models.Vae;

/// <summary>Ming-Image's decoded-channel contract, pinned to inclusionAI/Ming-Image@041945f5 (PR 3b-2 builds on it).
/// <list type="bullet">
/// <item>Latents are <em>divided</em> by the scalar scale (8.0064) before decode, then the shift (0) is added:
/// <c>diffusion/pipeline.py:702</c>, <c>latents = (latents / scaling_factor) + shift_factor</c>. <see cref="VaeConfig.MingImage"/>
/// and <c>QwenImageVaeDecoder</c> both divide.</item>
/// <item>The non-tiled decode clamps its output to [-1, 1]: <c>diffusion/autoencoder_kl_qwenimage.py:860</c>. The tiled path
/// (<c>tiled_decode</c>, :974) does not clamp; it blends tiles with <c>blend_v</c>/<c>blend_h</c> crossfades (:1019-1045).</item>
/// <item>The pipeline hands that output to diffusers' <c>VaeImageProcessor.postprocess</c> (<c>diffusion/pipeline.py:708</c>).
/// Its denormalize maps every channel with <c>x / 2 + 0.5</c> clamped to [0, 1] (diffusers code, not pinned by this repo), and
/// the 4-channel result becomes RGBA. Channel 3 is therefore alpha, on the same [0, 1] mapping as RGB.</item>
/// </list>
/// <para>This engine blends all four channels alike with normalized tent weights (<see cref="VaeTileAccumulator"/>), so alpha
/// and RGB share one seam treatment. That weighting is not upstream's crossfade: seam values may differ from upstream's tiled path
/// (no clamp, <c>blend_v</c>/<c>blend_h</c>). Verify the seams against upstream in PR 3b-2. <see cref="ToUnit"/> applies the final mapping.</para></summary>
internal static class MingImageVaeOutput
{
    /// <summary>Decoder channels: R, G, B, then alpha.</summary>
    public const int Channels = 4;

    /// <summary>The channel that becomes alpha.</summary>
    public const int AlphaChannel = 3;

    /// <summary>Maps one decoded value in [-1, 1] to the [0, 1] pixel range that diffusers' denormalize produces (clamped).</summary>
    public static float ToUnit(float decoded) => Math.Clamp(decoded * 0.5f + 0.5f, 0f, 1f);
}
