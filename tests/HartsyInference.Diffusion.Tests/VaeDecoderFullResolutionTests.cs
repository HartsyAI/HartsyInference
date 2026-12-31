using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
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

    [Theory]
    [InlineData(3584, 3584, true, -1, false)]
    [InlineData(3000, 3584, true, -1, false)]
    [InlineData(3583, 3583, true, -1, true)]
    [InlineData(3583, 3583, false, -1, false)]
    [InlineData(3582, 3582, true, -1, false)]
    [InlineData(3582, 3582, true, 2, true)]
    public void Flux2OnlyReclaimsWhenResidentBytesCoverThePostTrimShortfall(long freeMiB, long trimmedMiB, bool resident,
        long measuredMiB, bool reclaim)
    {
        const long MiB = 1L << 20;
        using IBackend gpu = SdxlDecodeMemoryTests.CreateBackend(DeviceKind.Cuda());
        SdxlDecodeMemoryTests.DecodeBackend state = (SdxlDecodeMemoryTests.DecodeBackend)gpu;
        state.Free = freeMiB * MiB;
        state.AfterTrim = trimmedMiB * MiB;
        state.Warm = resident;
        state.WeightBytes = measuredMiB < 0 ? -1 : measuredMiB * MiB;
        VaeDecoder decoder = new(VaeConfig.Flux2);
        using Tensor latent = new(new TensorShape(1, 32, 96, 96), DType.F32);
        using Tensor weight = new(new TensorShape(MiB / 2), DType.F16);
        Assert.Equal(reclaim, Flux2Pipeline.CanReclaimForDecode(gpu, VramPolicyRegistry.Resolve(gpu), decoder, latent, [weight]));
    }

    [Theory]
    [InlineData(true, true, 96)]
    [InlineData(false, false, 96)]
    [InlineData(false, true, 64)]
    public void Flux2DoesNotProbeForPinnedWeightsOrFixedDecodeRoutes(bool pinned, bool fullResolution, int edge)
    {
        KnobProfile profile = KnobProfile.Create("decode").With(EngineKnobs.VaeFullres, fullResolution);
        using IDisposable scope = KnobProfileScope.Push(pinned ? profile.With(EngineKnobs.KeepModels, true) : profile);
        using IBackend gpu = SdxlDecodeMemoryTests.CreateBackend(DeviceKind.Cuda());
        VaeDecoder decoder = new(VaeConfig.Flux2);
        using Tensor latent = new(new TensorShape(1, 32, edge, edge), DType.F32);
        Assert.False(Flux2Pipeline.CanReclaimForDecode(gpu, VramPolicyRegistry.Resolve(gpu), decoder, latent, []));
        Assert.Equal(0, ((SdxlDecodeMemoryTests.DecodeBackend)gpu).Probes);
    }
}
