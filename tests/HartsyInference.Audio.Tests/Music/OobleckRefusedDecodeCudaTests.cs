using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A decode the device refuses once, on a real card: the latent exists only there (ACE-Step makes it with a transpose and never reads it on the host),
/// and the parts that follow must still decode the right samples. Freeing the activations in the fallback drops that device-only latent.</summary>
/// <remarks>The refusing backend wraps the card in <see cref="ForwardingBackend"/>, which forwards every member except the few it counts and may refuse. Any
/// member the card's backend offers beyond the interface, or any check that the backend object is a <see cref="CudaBackend"/>, does not see through the wrapper.</remarks>
public sealed class OobleckRefusedDecodeCudaTests
{
    /// <summary>Parts of a different length sum in another order, and the card may round through TF32; a lost latent is wrong by the size of the signal.</summary>
    private const float RelativeBound = 1e-3f;

    private const int LatentChannels = 3;

    /// <summary>The song is shorter than the core, so the whole of it is asked for first, refused, and decoded again in parts.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ARefusedWholeSongGoesOnInPartsWithItsDeviceOnlyLatent() => RefusedDecode(frames: 300, refusedDecode: 1);

    /// <summary>The song is longer than the core and its second part is refused; the finished part stays, and the rest decodes in smaller parts.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ARefusedSecondPartGoesOnWithTheDeviceOnlyLatent() => RefusedDecode(frames: 1500, refusedDecode: 2);

    private static void RefusedDecode(int frames, int refusedDecode)
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        OobleckConfig config = TinyOobleck.ConfigWith(4, inputChannels: LatentChannels);
        Dictionary<string, Tensor> weights = TinyOobleck.StrongWeights(config);
        using OobleckVae vae = new(config);
        vae.LoadWeights(weights);
        using Tensor rows = new(new TensorShape(1, frames, LatentChannels), DType.F32);   // host rows [frames, channels]; only copies of it reach the card
        Span<float> values = rows.AsSpan<float>();
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Sin(i * 0.37f);

        float[] expected = Decode(vae, cuda, rows, frames, refusedDecode: 0, out ProbeBackend clean);
        float[] actual = Decode(vae, cuda, rows, frames, refusedDecode, out ProbeBackend refused);
        using (clean) using (refused)
        {
            float peak = expected.Max(Math.Abs);
            float difference = expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max();
            Assert.Equal(0, clean.Trims);
            Assert.Equal(1, refused.Trims);
            Assert.True(difference <= RelativeBound * peak,
                $"after the refusal the samples differ from the same card's run without one by {difference:E3} (peak {peak:E3}, bound {RelativeBound:E0} of the peak)");
            Assert.Equal(0, refused.ActivationFrees);
        }
        TinyOobleck.DisposeAll(weights);
    }

    /// <summary>One decode on the card: the latent is made there by a transpose and never read on the host, and the device refuses the first transpose
    /// convolution of decode number <paramref name="refusedDecode"/> once (0 for never). Returns the samples.</summary>
    private static float[] Decode(OobleckVae vae, CudaBackend cuda, Tensor rows, int frames, int refusedDecode, out ProbeBackend probe)
    {
        probe = ProbeBackend.Over(cuda);
        probe.ForwardMemoryCalls = true;
        probe.LatentChannels = LatentChannels;
        bool refused = false;
        ProbeBackend counting = probe;
        probe.Refuse = (name, _, _) =>
        {
            if (refused || refusedDecode == 0 || name != "ConvTranspose1d" || counting.Decodes != refusedDecode) return false;
            refused = true;
            return true;
        };
        using Tensor latent = new(new TensorShape(1, LatentChannels, frames), DType.F32);
        cuda.Transpose2D(latent, rows, frames, LatentChannels);
        using Tensor pcm = vae.DecodeInParts(probe.Backend, latent, 1024, CancellationToken.None, onPart: null);
        cuda.Sync();
        Assert.True(refusedDecode == 0 || refused, "the device never refused anything, so nothing was tested");
        return pcm.AsReadOnlySpan<float>().ToArray();
    }
}
