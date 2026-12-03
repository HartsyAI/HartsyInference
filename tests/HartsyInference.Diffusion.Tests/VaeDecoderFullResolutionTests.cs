using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Diffusion.Models.Vae;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class VaeDecoderFullResolutionTests
{
    /// <summary>A latent that fits one tile is decoded in one pass before any memory check (<c>DecodeTiled</c>'s shortcut), so the probe never reports it blocked and a caller
    /// never frees a denoiser for it.</summary>
    [Theory]
    [InlineData(64, 64)]
    [InlineData(32, 48)]
    [InlineData(1, 1)]
    public void ALatentThatFitsOneTile_IsNeverBlockedByMemory(int height, int width)
    {
        VaeDecoder decoder = new(VaeConfig.Flux2);
        using CpuBackend backend = new();
        Assert.False(decoder.FullResolutionBlockedByMemory(backend, 1, height, width));
    }
}
