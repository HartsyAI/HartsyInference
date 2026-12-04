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
        Assert.True(Run(backend) <= 1e-5);
    }

    /// <summary>With TF32 off (<c>numerics.noTf32</c>, read at construction) the CUDA convolutions are plain F32 and held to the CPU bound.</summary>
    [Trait("Category", "GpuIntegration")]
    [CudaRealWeightsFact("DUO_L3_VAE", "DUO_L3_IMAGE", "DUO_L3_REFERENCE")]
    public void TheCudaEncodeWithoutTf32MatchesUpstream()
    {
        using IBackend backend = OpenCuda(noTf32: true);
        Assert.True(Run(backend) <= 1e-5);
    }

    /// <summary>The default CUDA lane multiplies in TF32 (10-bit mantissa), which costs about three decimal places against F32.</summary>
    [Trait("Category", "GpuIntegration")]
    [CudaRealWeightsFact("DUO_L3_VAE", "DUO_L3_IMAGE", "DUO_L3_REFERENCE")]
    public void TheDefaultCudaEncodeStaysNearUpstream()
    {
        using IBackend backend = OpenCuda(noTf32: false);
        Assert.True(Run(backend) <= 5e-3);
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

    private double Run(IBackend backend)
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
            ReadOnlySpan<float> a = latent.AsReadOnlySpan<float>(), e = expected.AsReadOnlySpan<float>();
            Assert.Equal(e.Length, a.Length);
            double diff = 0, norm = 0, maxAbs = 0;
            for (int i = 0; i < e.Length; i++)
            {
                double d = a[i] - e[i];
                diff += d * d;
                norm += (double)e[i] * e[i];
                maxAbs = Math.Max(maxAbs, Math.Abs(d));
            }
            double relRms = Math.Sqrt(diff / norm);
            output.WriteLine($"{backend.GetType().Name} {width}x{height}: encode {watch.ElapsedMilliseconds} ms, relRMS {relRms:E2}, max |diff| {maxAbs:E2}");
            return relRms;
        }
        finally
        {
            foreach (Tensor tensor in owned)
            {
                tensor.Dispose();
            }
        }
    }
}
