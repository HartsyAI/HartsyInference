using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Tests.Duo;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The MiniMax-H3 video VAE's tiled, temporally chunked decode under an allocation fault at every point: each faulted decode
/// throws the fault and leaves no tensor alive, tile-major and block-major alike, and the unfaulted decode is unchanged.</summary>
/// <remarks>Non-parallel: the tensor probe and the knob store are process-wide seams.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3VideoVaeDecodeFaultTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryAllocationFaultInATiledDecodeReleasesEveryTensor(bool blockMajor)
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Path.Combine("Fixtures/Duo", "duo_l3b_codec_stream.safetensors"));
        using MiniMaxH3VideoVaeDecoder decoder = MiniMaxH3TinyPipeline.BuildDecoder(weights, tileSize: 32);
        using CpuBackend backend = new();
        using IDisposable knob = KnobProfile.Create("h3-decode-fault").With(EngineKnobs.VaeBlockMajorTiles, blockMajor).Push();
        // Eight latent frames decode as two temporal chunks (block-major tiles serve the single-frame decode only, so that case
        // takes one frame); 64 pixels at 32-pixel tiles cut a 2x2 grid of overlapping tiles.
        int frames = blockMajor ? 1 : 8;
        using Tensor latent = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape([1L, 24, frames, 4, 4]),
            MiniMaxH3DuoForwardTests.Values(9, 24 * frames * 4 * 4));
        Assert.True(decoder.Config.SplitTiles(64).Start.Length >= 2);
        float[] plain = Decode(decoder, backend, latent, blockMajor);
        int events;
        using (TensorFaultProbe counter = new())
        {
            Assert.Equal(plain, Decode(decoder, backend, latent, blockMajor));
            events = counter.Events;
        }

        List<string> failures = [];
        for (int n = 1; n <= events; n++)
        {
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            Exception? error = Record.Exception(() => Decode(decoder, backend, latent, blockMajor));
            if (error is not InjectedTensorFault)
            {
                failures.Add($"event {n}: {(error is null ? "no fault raised" : error.GetType().Name + ": " + error.Message)}");
            }
            failures.AddRange(probe.Leaks().Select(leak => $"event {n} ({probe.FaultSite}): {leak}"));
        }

        output.WriteLine($"{(blockMajor ? "block-major" : "tile-major")} decode: {events} events, each faulted once.");
        Assert.Equal(plain, Decode(decoder, backend, latent, blockMajor));
        Assert.True(failures.Count == 0, $"{failures.Count} problems over {events} events:{Environment.NewLine}"
            + string.Join(Environment.NewLine, failures.Take(40)));
    }

    private static unsafe float[] Decode(MiniMaxH3VideoVaeDecoder decoder, CpuBackend backend, Tensor latent, bool blockMajor)
    {
        using Tensor pixels = decoder.Decode(backend, latent, blockMajor);
        float[] values = new float[pixels.ElementCount];
        new ReadOnlySpan<float>((void*)pixels.DataPointer, values.Length).CopyTo(values);
        return values;
    }
}
