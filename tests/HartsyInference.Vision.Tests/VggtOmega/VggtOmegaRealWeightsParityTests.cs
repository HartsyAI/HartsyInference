using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.VggtOmega;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.VggtOmega;

/// <summary>
/// The released VGGT-Omega (<c>facebook/grog3d</c> <c>vggt_omega_1b_512.pt</c>, 1.14 B parameters) against upstream <c>vggt_omega</c> run by <c>tools/parity/vggt_omega_reference.py real</c>
/// on four photos resized to 512 tall: the CPU F32 reference's patch embedding, the first two frame and inter-frame blocks, the four taps, the pose encodings, depth and confidence.
/// The reference is torch float32; the released network runs its aggregator in bfloat16 on a GPU, so this is the F32 contract, not that run. Needs
/// <c>HARTSY_VGGT_OMEGA_WEIGHTS</c> (the <c>.pt</c>) and <c>HARTSY_VGGT_OMEGA_REFERENCE</c> (the reference file); otherwise reported as skipped.
/// </summary>
[Trait("Category", "Integration")]
public sealed class VggtOmegaRealWeightsParityTests(ITestOutputHelper output)
{
    private const string WeightsVariable = "HARTSY_VGGT_OMEGA_WEIGHTS";
    private const string ReferenceVariable = "HARTSY_VGGT_OMEGA_REFERENCE";

    [RealWeightsFact(WeightsVariable, ReferenceVariable)]
    public void TheReleasedModel_MatchesUpstreamOnFourPhotos()
    {
        using SafeTensorsLoader referenceLoader = new();
        referenceLoader.Load(Environment.GetEnvironmentVariable(ReferenceVariable)!);
        IReadOnlyDictionary<string, Tensor> reference = referenceLoader.GetAllTensors();
        using PytorchPickleLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable(WeightsVariable)!);
        Dictionary<string, Tensor> weights = loader.GetAllTensors();

        VggtOmegaConfig config = VggtOmegaConfig.Release;
        using VggtOmegaAggregator aggregator = new(config);
        aggregator.LoadWeights(weights);
        using VggtOmegaCameraHead camera = new(config);
        camera.LoadWeights(weights);
        VggtOmegaDenseHead dense = new(config);
        dense.LoadWeights(weights);

        Tensor images = reference["in.images"];
        int height = (int)images.Shape[2], width = (int)images.Shape[3];
        using CpuBackend backend = new();
        Dictionary<string, float[]> seen = [];
        System.Diagnostics.Stopwatch clock = System.Diagnostics.Stopwatch.StartNew();
        using VggtOmegaTokens tokens = aggregator.Encode(backend, images, (name, tensor) => seen[name] = tensor.AsReadOnlySpan<float>().ToArray());
        output.WriteLine($"aggregator {clock.Elapsed.TotalSeconds:F1} s");
        float[] pose = camera.Forward(backend, tokens);
        VggtOmegaDense maps = dense.Forward(backend, tokens, height, width);
        output.WriteLine($"all stages {clock.Elapsed.TotalSeconds:F1} s");

        List<string> failures = [];
        foreach (string name in new[] { "patch_embed", "frame0", "frame1", "inter0", "inter1" })
        {
            Compare($"ref.{name}", seen[name], reference, failures);
        }

        for (int i = 0; i < tokens.Taps.Length; i++)
        {
            Compare($"ref.tap{config.Taps[i]}", tokens.Taps[i].AsReadOnlySpan<float>().ToArray(), reference, failures);
        }

        Compare("ref.pose_enc", pose, reference, failures);
        Compare("ref.camera_token", tokens.CameraTokens(), reference, failures);
        Compare("ref.depth", maps.Depth, reference, failures);
        Compare("ref.depth_conf", maps.Confidence, reference, failures);
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    // Relative to the largest reference value: the F32 sums of a 24-block network differ in the last digits, and a depth map spans orders of magnitude.
    private void Compare(string key, float[] actual, IReadOnlyDictionary<string, Tensor> reference, List<string> failures)
    {
        ReadOnlySpan<float> want = reference[key].AsReadOnlySpan<float>();
        if (want.Length != actual.Length)
        {
            failures.Add($"{key}: {actual.Length} values, reference {want.Length}");
            return;
        }

        double worst = 0, scale = 0, sumSquares = 0, sumRef = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double d = actual[i] - want[i];
            worst = Math.Max(worst, Math.Abs(d));
            scale = Math.Max(scale, Math.Abs(want[i]));
            sumSquares += d * d;
            sumRef += (double)want[i] * want[i];
        }

        double relRms = Math.Sqrt(sumSquares / Math.Max(sumRef, 1e-30));
        output.WriteLine($"{key}: max abs {worst:E2}, relative RMS {relRms:E2} (largest value {scale:F3})");
        if (!(relRms <= 1e-4))
        {
            failures.Add($"{key}: relative RMS {relRms:E3}, max abs {worst:E3} against {scale:F3}");
        }
    }
}
