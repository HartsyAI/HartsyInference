using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

namespace HartsyInference.Diffusion.Utilities;

/// <summary>Host-side packing between the FLUX.2 VAE latent and Ideogram's token latents: the patch fold, its inverse, and the fixed
/// per-slot normalization (<see cref="Ideogram4LatentNorm"/>). A token's features run (patch row, patch column, channel), channel fastest.</summary>
public static unsafe class Ideogram4LatentOps
{
    /// <summary>The patch the normalization constants are laid out for: 2 x 2 latent pixels of 32 channels.</summary>
    private const int NormPatch = 2;

    /// <summary>Folds a VAE latent <c>[1, C, gridH·patch, gridW·patch]</c> into tokens <c>[1, gridH·gridW, patch²·C]</c>.</summary>
    public static Tensor PatchifyToTokens(Tensor vaeLatent, int gridH, int gridW, int patch)
    {
        ArgumentNullException.ThrowIfNull(vaeLatent);
        if (vaeLatent.DType != DType.F32 || vaeLatent.Shape.Rank != 4 || vaeLatent.Shape[2] != gridH * patch || vaeLatent.Shape[3] != gridW * patch)
        {
            throw new ArgumentException(
                $"VAE latent {vaeLatent.DType} {vaeLatent.Shape} does not match an F32 token grid {gridH}x{gridW} at patch {patch}.", nameof(vaeLatent));
        }
        return DiTUtils.PatchifyNCHW(vaeLatent, patch);
    }

    /// <summary>Unfolds tokens <c>[1, gridH·gridW, patch²·C]</c> into the VAE latent <c>[1, C, gridH·patch, gridW·patch]</c>.</summary>
    public static Tensor Unpatchify(Tensor tokens, int gridH, int gridW, int patch)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.DType != DType.F32 || tokens.Shape.Rank != 3 || tokens.Shape[1] != (long)gridH * gridW || tokens.Shape[2] % (patch * patch) != 0)
            throw new ArgumentException($"Tokens {tokens.DType} {tokens.Shape} are not an F32 {gridH}x{gridW} grid of {patch}x{patch} patches.", nameof(tokens));
        return DiTUtils.UnpatchifyToNCHW(tokens, (int)tokens.Shape[2] / (patch * patch), gridH, gridW, patch);
    }

    /// <summary>Model space to VAE space, in place: <c>z · scale + shift</c> on output tokens (2 x 2 patches).</summary>
    public static void ApplyLatentNorm(Tensor tokens)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        RequireChannels(tokens, NormPatch);
        float* z = (float*)tokens.DataPointer;
        float[] scale = Ideogram4LatentNorm.Scale;
        float[] shift = Ideogram4LatentNorm.Shift;
        long count = tokens.ElementCount / Ideogram4LatentNorm.Channels;
        for (long t = 0; t < count; t++, z += Ideogram4LatentNorm.Channels)
        {
            for (int c = 0; c < Ideogram4LatentNorm.Channels; c++)
                z[c] = z[c] * scale[c] + shift[c];
        }
    }

    /// <summary>VAE space to model space, in place: <c>(z − shift) / scale</c>. <paramref name="patch"/> is the tokens' patch; a reference
    /// token's 4 x 4 patch holds four 2 x 2 cells, and the constants tile over them.</summary>
    public static void ApplyInverseLatentNorm(Tensor tokens, int patch = NormPatch)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        int features = RequireChannels(tokens, patch);
        int channels = Ideogram4LatentNorm.Channels / (NormPatch * NormPatch);
        float* z = (float*)tokens.DataPointer;
        float[] scale = Ideogram4LatentNorm.Scale;
        float[] shift = Ideogram4LatentNorm.Shift;
        long count = tokens.ElementCount / features;
        for (long t = 0; t < count; t++)
        {
            for (int row = 0; row < patch; row++)
            {
                for (int col = 0; col < patch; col++, z += channels)
                {
                    int cell = (row % NormPatch * NormPatch + col % NormPatch) * channels;
                    for (int c = 0; c < channels; c++)
                        z[c] = (z[c] - shift[cell + c]) / scale[cell + c];
                }
            }
        }
    }

    private static int RequireChannels(Tensor tokens, int patch)
    {
        if (patch < NormPatch || patch % NormPatch != 0)
            throw new ArgumentOutOfRangeException(nameof(patch), patch, "The latent norm is defined per 2 x 2 cell.");
        int expected = Ideogram4LatentNorm.Channels / (NormPatch * NormPatch) * patch * patch;
        if ((int)tokens.Shape[2] != expected)
            throw new ArgumentException($"Token features {tokens.Shape[2]} != {expected} for a {patch} x {patch} patch.", nameof(tokens));
        return expected;
    }
}
