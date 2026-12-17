using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.VggtOmega;
using HartsyInference.Vulkan;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.VggtOmega;

/// <summary>
/// The tiny VGGT-Omega fixture of <see cref="VggtOmegaAggregatorTests"/> on the GPU backends, with every weight preloaded as the real pipeline does: the aggregator, both heads, the
/// tapped tokens, the camera pose and the dense depth and confidence against upstream's. The CPU tests cannot catch a fault of the device paths (the dense head's pixel shuffle, the
/// views regrouped on the device, preloaded weights). Skipped, with the reason printed, when the backend is absent. VGGT-Omega is non-commercial research code.
/// </summary>
[Trait("Category", "GpuIntegration")]
public sealed class VggtOmegaGpuTests(ITestOutputHelper output)
{
    private const string Fixture = "Fixtures/vggt_omega_tiny.safetensors";

    // Measured on the 3060 (relative RMS, worst output of the fixture): Vulkan 2.1e-6, CUDA with TF32 5.1e-4 (depth_conf), CUDA in plain F32 inside ExactGemmScope 2.1e-6 (depth;
    // depth_conf 1.5e-6): the CUDA deviation is TF32, and the exact run is as close as Vulkan. The bounds are about four times those, so a result near one of them is a finding.
    private const double VulkanBound = 8e-6;
    private const double CudaBound = 2e-3;
    private const double ExactBound = 8e-6;
    private double _bound;
    private bool _exact;

    private static readonly VggtOmegaConfig Tiny = new()
    {
        Dim = 128, Depth = 4, VitDepth = 1, Heads = 2, Registers = 3, RegisterBlocks = [1], Taps = [0, 1, 2, 3], StorageTokens = 4, Features = 8, DenseChannels = [4, 8, 8, 8],
        CameraDepth = 2,
    };

    [Fact]
    public void OnCuda_EveryOutputMatchesUpstream()
    {
        if (!CudaContext.IsAvailable())
        {
            output.WriteLine("SKIPPED: CUDA unavailable");
            return;
        }

        using CudaBackend backend = new(0, HartsyInference.LLM.Tests.CudaPtxDirectory.Resolve());
        Run(backend);
    }

    /// <summary>The same on CUDA inside <see cref="ExactGemmScope"/> (plain F32 matrix multiplies and attention, no TF32): shows whether the CUDA numbers above come from TF32.</summary>
    [Fact]
    public void OnCuda_UnderExactGemm_EveryOutputMatchesUpstream()
    {
        if (!CudaContext.IsAvailable())
        {
            output.WriteLine("SKIPPED: CUDA unavailable");
            return;
        }

        using CudaBackend backend = new(0, HartsyInference.LLM.Tests.CudaPtxDirectory.Resolve());
        using ExactGemmScope exact = new(backend);
        _exact = true;
        Run(backend);
    }

    [Fact]
    public void OnVulkan_EveryOutputMatchesUpstream()
    {
        VulkanBackend backend;
        try
        {
            backend = new VulkanBackend();
        }
        catch (Exception ex)
        {
            output.WriteLine($"SKIPPED: Vulkan unavailable ({ex.Message})");
            return;
        }

        using (backend)
        {
            Run(backend);
        }
    }

    private void Run(IBackend backend)
    {
        _bound = _exact ? ExactBound : backend.GetType().Name.Contains("Cuda", StringComparison.Ordinal) ? CudaBound : VulkanBound;
        output.WriteLine($"backend {backend.GetType().Name}{(_exact ? " (exact GEMM)" : "")}, build {(IsDebug ? "Debug" : "Release")}");
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        using VggtOmegaAggregator aggregator = new(Tiny);
        aggregator.LoadWeights(weights);
        using VggtOmegaCameraHead camera = new(Tiny);
        camera.LoadWeights(weights);
        VggtOmegaDenseHead dense = new(Tiny);
        dense.LoadWeights(weights);
        backend.PreloadWeights(aggregator.EnumerateWeights());
        backend.PreloadWeights(camera.EnumerateWeights());
        backend.PreloadWeights(dense.EnumerateWeights());
        List<string> failures = [];
        try
        {
            using VggtOmegaTokens tokens = aggregator.Encode(backend, weights["in.images"]);
            for (int i = 0; i < tokens.Taps.Length; i++)
            {
                Compare($"ref.tap{i}", ToArray(backend, tokens.Taps[i]), weights, failures);
            }

            Compare("ref.pose_enc", camera.Forward(backend, tokens), weights, failures);
            Compare("ref.camera_token", tokens.CameraTokens(), weights, failures);
            VggtOmegaDense result = dense.Forward(backend, tokens, 48, 64);
            Compare("ref.depth", result.Depth, weights, failures);
            Compare("ref.depth_conf", result.Confidence, weights, failures);
        }
        finally
        {
            backend.Sync();
            backend.FreeWeights(aggregator.EnumerateWeights());
            backend.FreeWeights(camera.EnumerateWeights());
            backend.FreeWeights(dense.EnumerateWeights());
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private static float[] ToArray(IBackend backend, Tensor tensor)
    {
        backend.Sync();
        return tensor.AsReadOnlySpan<float>().ToArray();
    }

    private static bool IsDebug =>
#if DEBUG
        true;
#else
        false;
#endif

    private void Compare(string key, float[] actual, IReadOnlyDictionary<string, Tensor> weights, List<string> failures)
    {
        ReadOnlySpan<float> want = weights[key].AsReadOnlySpan<float>();
        if (want.Length != actual.Length)
        {
            failures.Add($"{key}: {actual.Length} values, reference {want.Length}");
            return;
        }

        double worst = 0, scale = 0, sum = 0, norm = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            double d = actual[i] - want[i];
            worst = double.IsNaN(d) ? double.PositiveInfinity : Math.Max(worst, Math.Abs(d));
            scale = Math.Max(scale, Math.Abs(want[i]));
            sum += d * d;
            norm += (double)want[i] * want[i];
        }

        double relative = Math.Sqrt(sum / Math.Max(norm, 1e-30));
        output.WriteLine($"{key}: relative RMS {relative:E2}, max abs {worst:E2} (largest value {scale:F3})");
        if (!(relative <= _bound) || double.IsInfinity(worst))
        {
            failures.Add($"{key}: relative RMS {relative:E3}, max abs {worst:E3} against {scale:F3}");
        }
    }
}
