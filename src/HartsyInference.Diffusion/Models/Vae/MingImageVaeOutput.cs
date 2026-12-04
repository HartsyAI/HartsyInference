namespace HartsyInference.Diffusion.Models.Vae;

/// <summary>Ming-Image's decoded-channel contract, pinned to inclusionAI/Ming-Image@041945f5 (PR 3b-2 builds on it).
/// <list type="bullet">
/// <item>Latents are <em>divided</em> by the scalar scale (8.0064) before decode, then the shift (0) is added:
/// <c>diffusion/pipeline.py:702</c>, <c>latents = (latents / scaling_factor) + shift_factor</c>. <see cref="VaeConfig.MingImage"/>
/// and <c>QwenImageVaeDecoder</c> both divide.</item>
/// <item>Upstream never tiles the VAE: <c>use_tiling = False</c> (<c>autoencoder_kl_qwenimage.py:725</c>) and no caller enables it. Its
/// decode is always the full image, which clamps its output to [-1, 1] (<c>:860</c>).</item>
/// <item>The pipeline hands that output to diffusers' <c>VaeImageProcessor.postprocess</c> (<c>diffusion/pipeline.py:708</c>).
/// Its denormalize maps every channel with <c>x / 2 + 0.5</c> clamped to [0, 1] (diffusers code, not pinned by this repo), and
/// the 4-channel result becomes RGBA. Channel 3 is therefore alpha, on the same [0, 1] mapping as RGB.</item>
/// </list>
/// <para>When the engine must tile (the full decode does not fit the budget), it blends all four channels alike with normalized tent
/// weights (<see cref="VaeTileAccumulator"/>). That is a hand-written seam, not upstream's: the seam test compares it against a
/// crossfade written from upstream's <c>blend_h</c> on a fixed geometry. The final [0, 1] mapping is <c>ImagePostProcessor</c>'s.</para></summary>
internal static class MingImageVaeOutput
{
    /// <summary>Decoder channels: R, G, B, then alpha.</summary>
    public const int Channels = 4;

    /// <summary>The channel that becomes alpha.</summary>
    public const int AlphaChannel = 3;

    /// <summary>The [0, 1] mapping of one decoded value, as diffusers' <c>denormalize</c> applies it: <c>x / 2 + 0.5</c>, clamped. The
    /// production path uses <c>ImagePostProcessor</c>, which applies the same mapping; the test pins the two together.</summary>
    public static float ToUnit(float decoded) => Math.Clamp(decoded * 0.5f + 0.5f, 0f, 1f);
}
