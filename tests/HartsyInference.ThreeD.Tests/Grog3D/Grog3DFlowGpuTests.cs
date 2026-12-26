using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>
/// The three point-conditioned flows of <see cref="Grog3DFlowParityTests"/> on the GPU backends, with every weight of the camera embedding, the point Perceiver and the flow preloaded
/// as the real pipeline does (<c>EnumerateWeights()</c> of each): the packed context, the voxel features, the adapter residual and the velocity against upstream's stage values. The CPU
/// tests cannot catch a fault of the device paths. Skipped, with the reason printed, when the backend is absent. Grog3D is non-commercial research code.
/// </summary>
[Trait("Category", "GpuIntegration")]
public sealed class Grog3DFlowGpuTests(ITestOutputHelper output)
{
    // Measured on the 3060 (relative RMS, worst stage over the three flows; the earlier stages stay near 4e-7 everywhere): the velocity is Vulkan 7.5e-7, CUDA with TF32 1.7e-4,
    // CUDA in plain F32 inside ExactGemmScope 5.5e-7: the CUDA deviation is TF32, and the exact run is as close as Vulkan. The bounds are about four times those, so a result near
    // one of them is a finding.
    private const double VulkanBound = 3e-6;
    private const double CudaBound = 7e-4;
    private const double ExactBound = 2.5e-6;
    private double _bound;
    private bool _exact;

    [Fact]
    public void OnCuda_EveryStageMatchesUpstream()
    {
        if (!CudaContext.IsAvailable())
        {
            output.WriteLine("SKIPPED: CUDA unavailable");
            return;
        }

        using CudaBackend backend = new(0, PtxDir());
        RunAll(backend);
    }

    [Fact]
    public void OnCuda_WithDynamicW8A8_EveryStageMatchesUpstream()
    {
        if (!CudaContext.IsAvailable())
        {
            output.WriteLine("SKIPPED: CUDA unavailable");
            return;
        }

        using CudaBackend backend = new(0, PtxDir()) { EnableW8A8 = true, HighPrecisionGemm = false };
        RunAll(backend);
        Assert.True(backend.EnableW8A8);
        Assert.False(backend.HighPrecisionGemm);
    }

    /// <summary>The same on CUDA inside <see cref="ExactGemmScope"/> (plain F32 matrix multiplies and attention, no TF32): shows whether the CUDA numbers above come from TF32.</summary>
    [Fact]
    public void OnCuda_UnderExactGemm_EveryStageMatchesUpstream()
    {
        if (!CudaContext.IsAvailable())
        {
            output.WriteLine("SKIPPED: CUDA unavailable");
            return;
        }

        using CudaBackend backend = new(0, PtxDir());
        using ExactGemmScope exact = new(backend);
        _exact = true;
        RunAll(backend);
    }

    [Fact]
    public void OnVulkan_EveryStageMatchesUpstream()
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
            RunAll(backend);
        }
    }

    private void RunAll(IBackend backend)
    {
        _bound = _exact ? ExactBound : backend.GetType().Name.Contains("Cuda", StringComparison.Ordinal) ? CudaBound : VulkanBound;
        output.WriteLine($"backend {backend.GetType().Name}{(_exact ? " (exact GEMM)" : "")}, build {(IsDebug ? "Debug" : "Release")}");
        List<string> failures = [];
        Structure(backend, failures);
        Geometry(backend, failures);
        Texture(backend, failures);
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private void Structure(IBackend backend, List<string> failures)
    {
        using Grog3DFlowParityTests.Fixture fixture = Grog3DFlowParityTests.Fixture.Open("ss");
        using Trellis2FlowWeights weights = fixture.Weights(Grog3DFlowParityTests.Config(true, 2, 2));
        using Trellis2SparseStructureFlow flow = new(weights);
        backend.PreloadWeights(flow.EnumerateWeights());
        (Tensor context, Tensor state, Tensor residual) = fixture.Stages(backend, weights, Grog3DFlowParityTests.Resolution);
        using Tensor c = context, s = state, r = residual;
        Compare("ss context", context, fixture["ss.ref.context"], failures);
        Compare("ss voxel features", state, fixture["ss.ref.state"], failures);
        Compare("ss residual", residual, fixture["ss.ref.residual"], failures);
        using Tensor velocity = flow.Forward(backend, fixture["ss.in.x"], fixture["ss.in.t"].AsReadOnlySpan<float>()[0], context, null, [residual]);
        Compare("ss velocity", velocity, fixture["ss.ref.velocity"], failures);
        backend.Sync();
        backend.FreeWeights(flow.EnumerateWeights());
    }

    private void Geometry(IBackend backend, List<string> failures)
    {
        using Grog3DFlowParityTests.Fixture fixture = Grog3DFlowParityTests.Fixture.Open("geo");
        using Trellis2FlowWeights weights = fixture.Weights(Grog3DFlowParityTests.Config(false, 3, 3));
        using Trellis2SlatFlow flow = new(weights);
        backend.PreloadWeights(flow.EnumerateWeights());
        int[] coords = fixture.Coords();
        (Tensor context, Tensor state, Tensor residual) = fixture.Stages(backend, weights, Grog3DFlowParityTests.Resolution, coords);
        using Tensor c = context, s = state, r = residual;
        Compare("geo context", context, fixture["geo.ref.context"], failures);
        Compare("geo voxel features", state, fixture["geo.ref.state"], failures);
        Compare("geo residual", residual, fixture["geo.ref.residual"], failures);
        using Tensor x = fixture["geo.in.x"].Reshape(new TensorShape(1, coords.Length / 4, 3));
        using Tensor velocity = flow.Forward(backend, x, coords, fixture["geo.in.t"].AsReadOnlySpan<float>()[0], context, null, [residual]);
        Compare("geo velocity", velocity, fixture["geo.ref.velocity"], failures);
        backend.Sync();
        backend.FreeWeights(flow.EnumerateWeights());
    }

    private void Texture(IBackend backend, List<string> failures)
    {
        using Grog3DFlowParityTests.Fixture fixture = Grog3DFlowParityTests.Fixture.Open("tex");
        using Trellis2FlowWeights weights = fixture.Weights(Grog3DFlowParityTests.Config(false, 6, 3));
        using Trellis2TextureFlow flow = new(weights);
        backend.PreloadWeights(flow.EnumerateWeights());
        int[] coords = fixture.Coords();
        int n = coords.Length / 4;
        (Tensor context, Tensor state, Tensor residual) = fixture.Stages(backend, weights, Grog3DFlowParityTests.Resolution, coords);
        using Tensor c = context, s = state, r = residual;
        Compare("tex context", context, fixture["tex.ref.context"], failures);
        Compare("tex voxel features", state, fixture["tex.ref.state"], failures);
        Compare("tex residual", residual, fixture["tex.ref.residual"], failures);
        using Tensor x = fixture["tex.in.x"].Reshape(new TensorShape(1, n, 3)), concat = fixture["tex.in.concat"].Reshape(new TensorShape(1, n, 3));
        using Tensor velocity = flow.Forward(backend, x, concat, coords, fixture["tex.in.t"].AsReadOnlySpan<float>()[0], context, null, [residual]);
        Compare("tex velocity", velocity, fixture["tex.ref.velocity"], failures);
        backend.Sync();
        backend.FreeWeights(flow.EnumerateWeights());
    }

    internal static string PtxDir()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string candidate = Path.Combine(dir.FullName, "src", "HartsyInference.Cuda", "Ptx");
            if (Directory.Exists(candidate))
            {
                return candidate;
            }
        }

        throw new DirectoryNotFoundException("src/HartsyInference.Cuda/Ptx not found above the test output directory.");
    }

    private static bool IsDebug =>
#if DEBUG
        true;
#else
        false;
#endif

    private void Compare(string stage, Tensor actual, Tensor expected, List<string> failures)
    {
        if (actual.ElementCount != expected.ElementCount)
        {
            failures.Add($"{stage}: {actual.ElementCount} values, reference {expected.ElementCount}");
            return;
        }

        ReadOnlySpan<float> x = actual.AsReadOnlySpan<float>(), y = expected.AsReadOnlySpan<float>();
        double worst = 0, sum = 0, norm = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double d = x[i] - y[i];
            worst = double.IsNaN(d) ? double.PositiveInfinity : Math.Max(worst, Math.Abs(d));
            sum += d * d;
            norm += (double)y[i] * y[i];
        }

        double relative = Math.Sqrt(sum / Math.Max(norm, 1e-30));
        output.WriteLine($"{stage}: relative RMS {relative:E2}, max abs {worst:E2}, values {x.Length}");
        if (!(relative <= _bound) || double.IsInfinity(worst))
        {
            failures.Add($"{stage}: relative RMS {relative:E3}, max abs {worst:E3}");
        }
    }
}
