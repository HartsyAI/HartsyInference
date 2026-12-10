using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>The released Bernini-R 1.3B weights, one forward with a target, a source video and a reference image: the hidden state
/// after each of the 30 blocks and the velocity, against ByteDance's transformer. The reference comes from
/// <c>tests/python-reference/dump_bernini.py real</c>. Set <c>HARTSY_BERNINI_WEIGHTS</c> to the Comfy-Org checkpoint and
/// <c>HARTSY_BERNINI_REFERENCE</c> to the dump.</summary>
[Trait("Category", "Integration")]
public sealed class BerniniRealWeightTests(ITestOutputHelper output)
{
    private const string Weights = "HARTSY_BERNINI_WEIGHTS", Reference = "HARTSY_BERNINI_REFERENCE";

    [RealWeightsFact(Weights, Reference)]
    public void EveryBlockMatchesTheReferenceOnTheCpu()
    {
        using CpuBackend backend = new();
        Compare(backend, 2e-5);
    }

    [CudaRealWeightsFact(Weights, Reference)]
    [Trait("Category", "GpuIntegration")]
    public void EveryBlockMatchesTheReferenceOnCuda()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        Compare(backend, 2e-2);
    }

    private void Compare(IBackend backend, double tolerance)
    {
        string dumpDir = Path.Combine(Path.GetTempPath(), $"hartsy-bernini-{Guid.NewGuid():N}");
        using CheckpointSource source = CheckpointSource.Open(Environment.GetEnvironmentVariable(Weights)!);
        using SafeTensorsLoader reference = new();
        reference.Load(Environment.GetEnvironmentVariable(Reference)!);
        Dictionary<string, Tensor> weights = WanVideoCheckpointConverter.Convert(source.Weights, source.Header.Metadata).Transformer;
        WanVideoConfig config = WanConfigDetector.Detect(weights);
        using WanVideoTransformer transformer = new(config);
        transformer.LoadWeights(weights);
        using Tensor noise = reference.GetTensor("noise"), video = reference.GetTensor("video"), image = reference.GetTensor("image");
        using Tensor batched = reference.GetTensor("prompt"), expected = reference.GetTensor("velocity");
        using Tensor prompt = new(new TensorShape(batched.Shape[1], batched.Shape[2]), DType.F32);
        batched.AsReadOnlySpan<float>().CopyTo(prompt.AsSpan<float>());
        try
        {
            backend.PreloadWeights(transformer.EnumerateWeights());
            using (KnobProfile.Create("bernini-layer-diff").With(EngineKnobs.WanDebugDir, dumpDir).Push())
            {
                using Tensor velocity = transformer.ForwardInContext(backend, noise, prompt, 694f,
                    [new WanContextLatent(video, 1f), new WanContextLatent(image, 2f)]);
                double worst = 0;
                for (int block = 0; block < config.NumLayers; block++)
                {
                    using Tensor tap = reference.GetTensor($"block_{block}");
                    double error = RelativeRms(tap.AsReadOnlySpan<float>(), ReadDump(dumpDir, $"blocks_{block}"));
                    output.WriteLine($"block {block}: {error:E2}");
                    worst = Math.Max(worst, error);
                }
                double final = RelativeRms(expected.AsReadOnlySpan<float>(), velocity.AsReadOnlySpan<float>());
                output.WriteLine($"velocity: {final:E2}; worst block {worst:E2} (limit {tolerance:E0})");
                Assert.True(final <= tolerance && worst <= tolerance, $"velocity {final:E3}, worst block {worst:E3}, limit {tolerance:E0}");
            }
        }
        finally
        {
            backend.FreeWeights(transformer.EnumerateWeights());
            if (Directory.Exists(dumpDir)) Directory.Delete(dumpDir, recursive: true);
        }
    }

    private static float[] ReadDump(string dir, string name)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(dir, "layers", $"{name}.bin"));
        float[] values = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
        return values;
    }

    private static double RelativeRms(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, power = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double delta = (double)actual[i] - expected[i];
            error += delta * delta;
            power += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(error / power);
    }
}
