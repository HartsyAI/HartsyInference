using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class SdxlDecodeMemoryTests
{
    private const long MiB = 1L << 20;

    [Theory]
    [InlineData(64, 64, 4, 1, 3840)]
    [InlineData(128, 128, 4, 1, 3840)]
    [InlineData(128, 32, 4, 1, 2688)]
    [InlineData(32, 32, 4, 1, 2112)]
    [InlineData(64, 64, 2, 1, 2688)]
    [InlineData(64, 64, 4, 2, 5376)]
    public void TileEstimateBoundsEachEdgeAndReusesOneIm2ColBuffer(int h, int w, int elementBytes, int batch, long expectedMiB)
    {
        Assert.Equal(expectedMiB * MiB, VaeDecoder.EstimateTiledDecodeBytes(VaeConfig.Sdxl, h, w, elementBytes, batch));
    }

    [Fact]
    public void TileEstimateUsesDecoderWidthsAndRefusesInvalidGeometry()
    {
        VaeConfig config = VaeConfig.Sdxl with { DecoderBlockOutChannels = [96, 192, 384, 384] };
        Assert.Equal(3264 * MiB, VaeDecoder.EstimateTiledDecodeBytes(config, 64, 64, 4, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => VaeDecoder.EstimateTiledDecodeBytes(config, 0, 64, 4, 1));
        VaeConfig oversized = config with { DecoderBlockOutChannels = Enumerable.Repeat(512, 32).ToArray() };
        Assert.Throws<OverflowException>(() => VaeDecoder.EstimateTiledDecodeBytes(oversized, 64, 64, 4, 1));
    }

    [Theory]
    [InlineData(97, 97, false, false)]
    [InlineData(0, 0, false, false)]
    [InlineData(3840, 3840, false, false)]
    [InlineData(3840, 3840, true, true)]
    [InlineData(3841, 3841, false, true)]
    [InlineData(97, 3841, false, true)]
    public void AutoIncludesOnlyMissingVaeUploadsAndRechecksAfterTrim(long freeMiB, long trimmedMiB, bool warm, bool keep)
    {
        using IBackend gpu = CreateBackend(DeviceKind.Cuda());
        DecodeBackend state = (DecodeBackend)gpu;
        state.Free = freeMiB * MiB;
        state.AfterTrim = trimmedMiB * MiB;
        state.Warm = warm;
        using Tensor unet = new(new TensorShape(1), DType.F32);
        using Tensor decoder = new(new TensorShape(MiB / 4), DType.F32);
        using Tensor latent = new(new TensorShape(1, 4, 64, 64), DType.F32);
        Assert.Equal(keep, SdxlPipeline.PrepareDecode(gpu, gpu, [unet], VaeConfig.Sdxl, [decoder], latent));
        Assert.Equal(1, state.Syncs);
        if (keep) Assert.Empty(state.Freed);
        else Assert.Same(unet, Assert.Single(state.Freed));
        Assert.Equal(DType.F32, latent.DType);
    }

    [Theory]
    [InlineData(LeverState.On, false, true)]
    [InlineData(LeverState.Off, true, false)]
    [InlineData(LeverState.Auto, true, true)]
    [InlineData(LeverState.Auto, false, false)]
    public void ExplicitRetentionHasPriorityOverLiveRoom(LeverState lever, bool knob, bool keep)
    {
        using IDisposable scope = KnobProfileScope.Push(KnobProfile.Create("retention").With(EngineKnobs.KeepModels, knob));
        using IBackend gpu = CreateBackend(DeviceKind.Cuda(), lever);
        Assert.Equal(keep, SdxlPipeline.RequiresUnetRetention(VramPolicyRegistry.Resolve(gpu)));
        using Tensor weight = new(new TensorShape(1), DType.F32);
        using Tensor latent = new(new TensorShape(1, 4, 64, 64), DType.F32);
        Assert.Equal(keep, SdxlPipeline.PrepareDecode(gpu, gpu, [weight], VaeConfig.Sdxl, [], latent));
        Assert.Equal(0, ((DecodeBackend)gpu).Probes);
        if (keep) Assert.Empty(((DecodeBackend)gpu).Freed);
        else Assert.Same(weight, Assert.Single(((DecodeBackend)gpu).Freed));
    }

    [Fact]
    public void AutoRetainsWhenDecoderHasItsOwnDevice()
    {
        using IBackend gpu = CreateBackend(DeviceKind.Cuda());
        using IBackend other = CreateBackend(DeviceKind.Cuda(1));
        using Tensor latent = new(new TensorShape(1, 4, 64, 64), DType.F32);
        Assert.True(SdxlPipeline.PrepareDecode(gpu, other, [], VaeConfig.Sdxl, [], latent));
        Assert.Equal(0, ((DecodeBackend)gpu).Probes);
        Assert.Equal(0, ((DecodeBackend)other).Probes);
    }

    /// <summary>A memory probe with a two GiB im2col band cap and configurable weight residency.</summary>
    internal static IBackend CreateBackend(DeviceKind device, LeverState keep = LeverState.Auto)
    {
        IBackend backend = DispatchProxy.Create<IBackend, DecodeBackend>();
        ((DecodeBackend)backend).Device = device;
        VramPolicyRegistry.Set(backend, new VramPolicy { Tier = VramTier.Auto, KeepResident = keep });
        return backend;
    }

    public class DecodeBackend : DispatchProxy
    {
        public DeviceKind Device { get; set; }
        public long Free { get; set; }
        public long AfterTrim { get; set; }
        public bool Warm { get; set; }
        public long WeightBytes { get; set; } = -1;
        public int Syncs { get; private set; }
        public int Probes { get; private set; }
        public List<Tensor> Freed { get; } = [];

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_Device": return Device;
                case "get_Capabilities": return new BackendCapabilities { Name = "test", BandsIm2Col = true, Im2ColWorkspaceCapBytes = 2L << 30 };
                case "Sync": Syncs++; return null;
                case "FreeMemoryBytes": Probes++; return Free;
                case "TrimMemoryPool": Free = AfterTrim; return null;
                case "IsWeightResident": return Warm;
                case "WeightDeviceBytes": return WeightBytes;
                case "FreeWeights": Freed.AddRange((IEnumerable<Tensor>)args![0]!); return null;
                case "Dispose": return null;
                default: throw new NotSupportedException(targetMethod?.Name);
            }
        }
    }
}
