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
/// <para>Status in PR 3a: <see cref="ToUnit"/> has no production caller yet. The alpha mapping and the [-1, 1] clamp are not applied to
/// the decoded output in this PR; PR 3b-2 wires them.</para>
/// <para>Tile clamp difference: this engine's <c>QwenImageVaeDecoder.Decode</c> clamps every tile to [-1, 1] before
/// <see cref="VaeTileAccumulator"/> blends the tiles (the clamp at <c>QwenImageVaeDecoder.cs</c>, step 7). Upstream's tiled path
/// (<c>tiled_decode</c>, :974) calls the decoder directly and does not clamp per tile, and it blends with <c>blend_v</c>/<c>blend_h</c>
/// crossfades (:1019-1045). The seam values therefore differ from upstream. PR 3b-2 must verify seams against upstream.</para></summary>
internal static class MingImageVaeOutput
{
    /// <summary>Decoder channels: R, G, B, then alpha.</summary>
    public const int Channels = 4;

    /// <summary>The channel that becomes alpha.</summary>
    public const int AlphaChannel = 3;

    /// <summary>Maps one decoded value in [-1, 1] to the [0, 1] pixel range that diffusers' denormalize produces (clamped).</summary>
    public static float ToUnit(float decoded) => Math.Clamp(decoded * 0.5f + 0.5f, 0f, 1f);
}
