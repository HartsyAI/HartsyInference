using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>L3 parity on real weights: the Duo reference encode of one portrait against what <c>tests/python-reference/duo_l3_reference_oracle.py
/// real</c> wrote from upstream's own code on the same file and image. <c>DUO_L3_VAE</c> is a safetensors file holding the H3 video VAE encoder
/// (<c>encoder.*</c>, <c>quant_conv.*</c>; F16 is widened to F32, as the oracle does), <c>DUO_L3_IMAGE</c> the portrait and <c>DUO_L3_REFERENCE</c>
/// the oracle's output, whose metadata gives the size. The fitted pixels must be equal; the latent is held to relRMS 1e-5 in F32.</summary>
public sealed class DuoReferenceEncodeRealWeightParityTests(ITestOutputHelper output)
{
    private static readonly string[] Variables = ["DUO_L3_VAE", "DUO_L3_IMAGE", "DUO_L3_REFERENCE"];

    [Trait("Category", "Integration")]
    [RealWeightsFact("DUO_L3_VAE", "DUO_L3_IMAGE", "DUO_L3_REFERENCE")]
    public void TheCpuEncodeMatchesUpstream()
    {
        using CpuBackend backend = new();
        Assert.True(Run(backend).RelRms <= 1e-5);
    }

    /// <summary>The wired encode scopes exact F32 GEMMs itself, so a default CUDA backend (TF32 elsewhere) gives what a backend built with
    /// <c>numerics.noTf32</c> gives, and both are held to the CPU bound.</summary>
    [Trait("Category", "GpuIntegration")]
    [CudaRealWeightsFact("DUO_L3_VAE", "DUO_L3_IMAGE", "DUO_L3_REFERENCE")]
    public void TheCudaEncodeIsExactF32OnADefaultBackend()
    {
        (double exactRms, float[] exact) = RunOn(noTf32: true);
        (double wiredRms, float[] wired) = RunOn(noTf32: false);
        double lanes = RelRms(wired, exact, out double lanesMax);
        output.WriteLine($"default backend vs noTf32 backend: relRMS {lanes:E2}, max |diff| {lanesMax:E2}");
        Assert.True(exactRms <= 1e-5 && wiredRms <= 1e-5);
        Assert.True(lanes <= 1e-6);
    }

    private (double RelRms, float[] Latent) RunOn(bool noTf32)
    {
        using IBackend backend = OpenCuda(noTf32);
        return Run(backend);
    }
    private static IBackend OpenCuda(bool noTf32)
    {
        bool? previous = KnobStore.HasOverride(EngineKnobs.NoTf32) ? EngineKnobs.NoTf32.Value : null;
        KnobStore.Set(EngineKnobs.NoTf32, noTf32);
        try
        {
            return GpuDevices.OpenCuda();
        }
        finally
        {
            if (previous is { } value)
            {
                KnobStore.Set(EngineKnobs.NoTf32, value);
            }
            else
            {
                KnobStore.Clear(EngineKnobs.NoTf32);
            }
        }
    }

    private (double RelRms, float[] Latent) Run(IBackend backend)
    {
        string[] paths = Variables.Select(v => Environment.GetEnvironmentVariable(v)!).ToArray();
        using SafeTensorsLoader reference = new();
        reference.Load(paths[2]);
        int width = int.Parse(reference.Metadata!["width"]), height = int.Parse(reference.Metadata["height"]);
        ImageData image = ImageDataCodec.DecodeUpright(File.ReadAllBytes(paths[1]));
        byte[] fitted = DuoReferenceImage.Fit(image.Rgb, image.Width, image.Height, width, height);
        using (Tensor expectedFit = reference.GetTensor("fitted"))
        {
            Assert.Equal(expectedFit.AsReadOnlySpan<byte>().ToArray(), fitted);
        }

        using CheckpointSource checkpoint = CheckpointSource.Open(paths[0]);
        List<Tensor> owned = [];
        try
        {
            Dictionary<string, Tensor> weights = [];
            foreach ((string key, Tensor tensor) in checkpoint.Weights)
            {
                if (key.StartsWith("encoder.", StringComparison.Ordinal) || key.StartsWith("quant_conv.", StringComparison.Ordinal))
                {
                    Tensor wide = tensor.DType == DType.F32 ? tensor : tensor.CastTo(DType.F32);
                    if (!ReferenceEquals(wide, tensor))
                    {
                        owned.Add(wide);
                    }
                    weights[key] = wide;
                }
            }
            MiniMaxH3VideoVaeEncoder encoder = new();
            encoder.LoadWeights(weights);
            System.Diagnostics.Stopwatch watch = System.Diagnostics.Stopwatch.StartNew();
            using Tensor latent = DuoReferenceImage.EncodeLatent(backend, encoder, fitted, width, height);
            backend.FreeWeights(encoder.EnumerateWeights());
            using Tensor expected = reference.GetTensor("latent_f32");
            float[] actual = latent.AsReadOnlySpan<float>().ToArray();
            double relRms = RelRms(actual, expected.AsReadOnlySpan<float>(), out double maxAbs);
            output.WriteLine($"{backend.GetType().Name} {width}x{height}: encode {watch.ElapsedMilliseconds} ms, relRMS {relRms:E2}, max |diff| {maxAbs:E2}");
            return (relRms, actual);
        }
        finally
        {
            foreach (Tensor tensor in owned)
            {
                tensor.Dispose();
            }
        }
    }

    private static double RelRms(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, out double maxAbs)
    {
        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        maxAbs = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
            maxAbs = Math.Max(maxAbs, Math.Abs(d));
        }
        return Math.Sqrt(diff / norm);
    }
}