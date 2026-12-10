using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The released HunyuanVideo-1.5 VAE decode against MovieRoll's own streaming VAE (<c>dump_hy15_vae_real.py</c>, upstream <c>0b5f73e</c>, CPU F32),
/// on a seeded latent. The latent is divided by the reference's scaling factor first, as <c>MovieRollPipeline.Generate</c> does, and the engine decode is compared
/// with upstream's T-cache streaming decode (the decode its pipeline runs) by relative RMS and max abs error.
/// Environment: <c>MOVIEROLL_VAE_PATH</c> the released <c>diffusion_pytorch_model.safetensors</c>, <c>MOVIEROLL_VAE_REF</c> the dumper's output. Skipped (reported,
/// not passed) when either is unset or no CUDA device opens (the CUDA fact).</summary>
public sealed class MovieRollVaeRealWeightsTests(ITestOutputHelper output)
{
    /// <summary>The bounds on the relative RMS of the decoded frames: the CPU F32 chunked decode measured 1.7e-6 on 2026-12-03, so 1e-5; the CUDA decode measured 1.2e-4
    /// to 1.3e-4 (whole clip, chunks of two and of one, RTX 3060, the same day; its convs run TF32), so 5e-4. Both are in the PARITY row.</summary>
    private const double CpuRelativeRmsBound = 1e-5;
    private const double CudaRelativeRmsBound = 5e-4;

    [RealWeightsFact("MOVIEROLL_VAE_PATH", "MOVIEROLL_VAE_REF")]
    public void CpuDecode_MatchesUpstreamsStreamingDecode()
    {
        using IBackend backend = new CpuBackend();
        Decode(backend, chunkFrames: 2);
    }

    [Trait("Category", "GpuIntegration")]
    [CudaRealWeightsFact("MOVIEROLL_VAE_PATH", "MOVIEROLL_VAE_REF")]
    public void CudaDecode_MatchesUpstreamsStreamingDecode()
    {
        using IBackend backend = GpuDevices.OpenCuda();
        // MOVIEROLL_VAE_CHUNKS lists the chunk sizes to run (0 is the whole clip); the default runs the whole clip, chunks of two and chunks of one (the size the pipeline uses at 480x272 and above).
        string chunks = Environment.GetEnvironmentVariable("MOVIEROLL_VAE_CHUNKS") ?? "0,2,1";
        foreach (int chunk in chunks.Split(',').Select(int.Parse)) Decode(backend, chunk);
    }

    /// <param name="chunkFrames">Latent frames per chunk of the streaming decode; 0 decodes the whole clip in one pass.</param>
    private void Decode(IBackend backend, int chunkFrames)
    {
        using SafeTensorsLoader weights = new();
        weights.Load(Environment.GetEnvironmentVariable("MOVIEROLL_VAE_PATH")!);
        using SafeTensorsLoader reference = new();
        reference.Load(Environment.GetEnvironmentVariable("MOVIEROLL_VAE_REF")!);

        HunyuanVideo15VaeConfig config = HunyuanVideo15VaeConfig.Default;
        float referenceScale = reference.GetTensor("scaling_factor").AsReadOnlySpan<float>()[0];
        Assert.Equal(referenceScale, config.ScalingFactor, 1e-6f);

        using HunyuanVideo15Vae vae = new(config);
        vae.LoadWeights(weights.GetAllTensors());
        using Tensor latent = reference.GetTensor("latent");
        using Tensor unscaled = new(latent.Shape, DType.F32);
        backend.Scale(unscaled, latent, 1f / config.ScalingFactor);
        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        using Tensor decoded = chunkFrames == 0 ? vae.Decode(backend, unscaled) : vae.Decode(backend, unscaled, chunkFrames);
        backend.Sync();
        output.WriteLine($"VAE_TIME backend={backend.GetType().Name} chunkFrames={chunkFrames} decode {clock.Elapsed.TotalSeconds:F1} s");

        Tensor expected = reference.GetTensor("decoded_streaming");
        // The whole-clip decode is optional in the reference file (dump_hy15_vae_real.py --skip-whole: too large at 864x480); without it, only the streaming comparison runs.
        Tensor? whole = reference.GetAllTensors().ContainsKey("decoded_whole") ? reference.GetTensor("decoded_whole") : null;
        Assert.Equal(expected.Shape, decoded.Shape);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>();
        ReadOnlySpan<float> a = decoded.AsReadOnlySpan<float>();
        double squares = 0, diffSquares = 0, wholeDiffSquares = 0;
        float max = 0f;
        ReadOnlySpan<float> w = whole is null ? ReadOnlySpan<float>.Empty : whole.AsReadOnlySpan<float>();
        for (int i = 0; i < e.Length; i++)
        {
            double d = a[i] - e[i];
            squares += (double)e[i] * e[i];
            diffSquares += d * d;
            if (whole is not null)
            {
                double dw = a[i] - w[i];
                wholeDiffSquares += dw * dw;
            }
            if (Math.Abs(d) > max) max = (float)Math.Abs(d);
        }
        double relative = Math.Sqrt(diffSquares / squares);
        output.WriteLine($"VAE_REAL backend={backend.GetType().Name} chunkFrames={chunkFrames} shape=[{string.Join(",", decoded.Shape)}] relativeRms={relative:E3} maxAbs={max:E3} "
            + $"vsWholeRelativeRms={(whole is null ? "n/a" : Math.Sqrt(wholeDiffSquares / squares).ToString("E3"))} referenceRms={Math.Sqrt(squares / e.Length):F4}");
        double bound = backend is CpuBackend ? CpuRelativeRmsBound : CudaRelativeRmsBound;
        Assert.True(relative <= bound, $"relative RMS {relative:E3} exceeds {bound:E0}.");
    }
}
