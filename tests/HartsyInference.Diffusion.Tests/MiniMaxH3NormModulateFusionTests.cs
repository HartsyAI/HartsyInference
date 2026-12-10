using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The bounds of the MiniMax-H3 block's fused RMS norm and modulate (one <see cref="IBackend.NormModulate"/> launch)
/// against the two-launch pair it replaces, fixed before the first run. The error of a row is <c>max |y − ref| / max |ref|</c>
/// over the row (a per-element ratio blows up where <c>a·(1+scale) + shift</c> cancels); a tensor's error is its worst row.</summary>
internal static class MiniMaxH3NormModulateFusionBounds
{
    /// <summary>One site against the F64 oracle: F32 rounding of four products plus the norm factor's reduction order.</summary>
    public const double Site = 2e-6;

    /// <summary>One site, fused against the two-launch pair on the same backend.</summary>
    public const double SitePair = 2e-6;

    /// <summary>A whole tiny forward, fused against the two-launch pair (<c>numerics.h3NormModulateFusion=false</c>).</summary>
    public const double Forward = 1e-5;
}

/// <summary>One block site's inputs at H3's real width: <c>rows</c> tokens, a modulation table of six rows (timestep × modality,
/// as the block's index addresses it) and an F64 oracle of <c>rmsnorm(h)·w·(1+scale) + shift</c>.</summary>
internal sealed class MiniMaxH3NormModulateSite : IDisposable
{
    public const int Width = 5376, Rows = 48, ModRows = 6;
    public const float Eps = 1e-5f;

    private readonly float[] _h, _w, _scale, _shift;
    private readonly int[] _index;

    /// <param name="large">Rows of mixed magnitude reaching 2.7e6, as H3's residual stream does on real weights; otherwise
    /// values near 1.</param>
    public MiniMaxH3NormModulateSite(bool large, int seed = 11)
    {
        Random rng = new(seed);
        _h = new float[Rows * Width];
        for (int i = 0; i < _h.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2 - 1);
            // A few columns carry most of the energy in the large case, the rest sit three to six decades lower.
            _h[i] = !large ? v : (i % Width) % 97 == 0 ? v * 2.7e6f : v * MathF.Pow(10f, 3 + (float)rng.NextDouble() * 3);
        }
        _w = Fill(rng, Width, 0.5, 1.5);
        _scale = Fill(rng, ModRows * Width, -0.5, 0.5);
        _shift = Fill(rng, ModRows * Width, -1, 1);
        _index = new int[Rows];
        for (int r = 0; r < Rows; r++) _index[r] = rng.Next(ModRows);
        H = Make(new TensorShape(Rows, 1, Width), _h);
        Weight = Make(new TensorShape(Width), _w);
        Scale = Make(new TensorShape(ModRows, Width), _scale);
        Shift = Make(new TensorShape(ModRows, Width), _shift);
        Index = new Tensor(new TensorShape(Rows), DType.I32);
        _index.AsSpan().CopyTo(Index.AsSpan<int>());
    }

    public Tensor H { get; }
    public Tensor Weight { get; }
    public Tensor Scale { get; }
    public Tensor Shift { get; }
    public Tensor Index { get; }

    /// <summary>Runs the site through the transformer's own helper on <paramref name="backend"/>, fused or as the pair.</summary>
    public float[] Run(IBackend backend, bool fuse)
    {
        using Tensor y = MiniMaxH3Transformer.NormThenModulate(backend, H, Weight, Eps, DType.F32, Shift, Scale, Index, null, fuse);
        backend.Sync();
        return y.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>The site in F64.</summary>
    public double[] Oracle()
    {
        double[] y = new double[_h.Length];
        for (int r = 0; r < Rows; r++)
        {
            double sumSq = 0;
            for (int d = 0; d < Width; d++) sumSq += (double)_h[r * Width + d] * _h[r * Width + d];
            double factor = 1.0 / Math.Sqrt(sumSq / Width + Eps);
            int m = _index[r];
            for (int d = 0; d < Width; d++)
            {
                y[r * Width + d] = _h[r * Width + d] * factor * _w[d] * (1.0 + _scale[m * Width + d]) + _shift[m * Width + d];
            }
        }
        return y;
    }

    /// <summary>The worst row's <c>max |a − b| / max |b|</c>.</summary>
    public static double RowError(ReadOnlySpan<float> a, ReadOnlySpan<double> b, int width)
    {
        double worst = 0;
        for (int start = 0; start < b.Length; start += width)
        {
            double diff = 0, mag = 0;
            for (int d = start; d < start + width; d++)
            {
                if (!float.IsFinite(a[d])) return double.PositiveInfinity;
                diff = Math.Max(diff, Math.Abs(a[d] - b[d]));
                mag = Math.Max(mag, Math.Abs(b[d]));
            }
            worst = Math.Max(worst, mag == 0 ? diff : diff / mag);
        }
        return worst;
    }

    public static double RowError(float[] a, float[] b, int width) =>
        RowError(a, Array.ConvertAll(b, v => (double)v), width);

    public void Dispose()
    {
        H.Dispose();
        Weight.Dispose();
        Scale.Dispose();
        Shift.Dispose();
        Index.Dispose();
    }

    private static float[] Fill(Random rng, int count, double lo, double hi)
    {
        float[] v = new float[count];
        for (int i = 0; i < count; i++) v[i] = (float)(lo + rng.NextDouble() * (hi - lo));
        return v;
    }

    private static Tensor Make(TensorShape shape, float[] values)
    {
        Tensor t = new(shape, DType.F32);
        values.AsSpan().CopyTo(t.AsSpan<float>());
        return t;
    }

    /// <summary>Asserts one backend's site: fused and pair each against the oracle, and fused against the pair.</summary>
    public static void AssertSite(IBackend backend, bool large, ITestOutputHelper output, string label)
    {
        using MiniMaxH3NormModulateSite site = new(large);
        double[] oracle = site.Oracle();
        float[] fused = site.Run(backend, fuse: true);
        float[] pair = site.Run(backend, fuse: false);
        double fusedErr = RowError(fused, oracle, Width), pairErr = RowError(pair, oracle, Width);
        double fusedVsPair = RowError(fused, pair, Width);
        int differing = 0;
        for (int i = 0; i < fused.Length; i++) if (BitConverter.SingleToInt32Bits(fused[i]) != BitConverter.SingleToInt32Bits(pair[i])) differing++;
        output.WriteLine($"{label} {(large ? "large (2.7e6)" : "unit")}: fused vs F64 {fusedErr:E3}, pair vs F64 {pairErr:E3}, "
            + $"fused vs pair {fusedVsPair:E3}, {differing} of {fused.Length} elements differ in bits");
        Assert.True(fusedErr <= MiniMaxH3NormModulateFusionBounds.Site, $"fused vs F64 {fusedErr} exceeds {MiniMaxH3NormModulateFusionBounds.Site}");
        Assert.True(fusedVsPair <= MiniMaxH3NormModulateFusionBounds.SitePair, $"fused vs pair {fusedVsPair} exceeds {MiniMaxH3NormModulateFusionBounds.SitePair}");
    }

    /// <summary>A tiny forward with the fusion on and off; asserts the outputs within the forward bound.</summary>
    public static void AssertForward(IBackend backend, MiniMaxH3TinyRoute route, int layers, ITestOutputHelper output, string label)
    {
        using MiniMaxH3TinyForward forward = new(route, layers);
        float[] fused = RunForward(forward, backend, fuse: true);
        float[] pair = RunForward(forward, backend, fuse: false);
        double err = RowError(fused, pair, fused.Length);
        bool identical = fused.AsSpan().SequenceEqual(pair);
        output.WriteLine($"{label} {route}, {layers} block(s): fused vs pair {err:E3} over {fused.Length} outputs{(identical ? ", bit-identical" : "")}");
        Assert.True(err <= MiniMaxH3NormModulateFusionBounds.Forward, $"forward fused vs pair {err} exceeds {MiniMaxH3NormModulateFusionBounds.Forward}");
    }

    private static float[] RunForward(MiniMaxH3TinyForward forward, IBackend backend, bool fuse)
    {
        using IDisposable scope = KnobProfile.Create("h3-norm-modulate-ab").With(EngineKnobs.H3NormModulateFusion, fuse).Push();
        (Tensor video, Tensor audio) = forward.Run(backend, shard: null);
        backend.Sync();
        using (video)
        using (audio)
        {
            return [.. video.AsReadOnlySpan<float>(), .. audio.AsReadOnlySpan<float>()];
        }
    }
}

/// <summary>CPU: the fused site and forward within the fixed bounds, and one launch fewer per site.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3NormModulateFusionTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3NormModulateFusionTests(ITestOutputHelper output) => _output = output;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FusedSiteIsWithinTheBoundOnCpu(bool large)
    {
        using CpuBackend cpu = new();
        MiniMaxH3NormModulateSite.AssertSite(cpu, large, _output, "CPU");
    }

    [Theory]
    [InlineData(MiniMaxH3TinyRoute.Dense, 1)]
    [InlineData(MiniMaxH3TinyRoute.Dense, 2)]
    [InlineData(MiniMaxH3TinyRoute.Chunked, 2)]
    [InlineData(MiniMaxH3TinyRoute.DenseTimestepRows, 2)]
    public void FusedForwardIsWithinTheBoundOnCpu(MiniMaxH3TinyRoute route, int layers)
    {
        using CpuBackend cpu = new();
        MiniMaxH3NormModulateSite.AssertForward(cpu, route, layers, _output, "CPU");
    }

    [Fact]
    public void FusedSiteIsOneLaunchWhereThePairIsTwo()
    {
        using CpuBackend cpu = new();
        using MiniMaxH3NormModulateSite site = new(large: false);
        Assert.Equal(new[] { "NormModulate" }, Launches(cpu, site, fuse: true, consumer: null));
        Assert.Equal(new[] { "RmsNorm", "NormModulate" }, Launches(cpu, site, fuse: false, consumer: null));
    }

    [Fact]
    public void AnFp8ConsumerKeepsTheNormLaunch()
    {
        using CpuBackend cpu = new();
        using MiniMaxH3NormModulateSite site = new(large: false);
        using Tensor fp8 = new(new TensorShape(16, MiniMaxH3NormModulateSite.Width), DType.F8E4M3) { Fp8InputScaleFactor = 0.5f };
        string[] launches = Launches(cpu, site, fuse: true, consumer: fp8);
        _output.WriteLine(string.Join(", ", launches));
        Assert.Equal("RmsNorm", launches[0]);
        Assert.Contains(nameof(IBackend.TryAffineBroadcastRowIndexedToFp8), launches);
    }

    private static string[] Launches(IBackend target, MiniMaxH3NormModulateSite site, bool fuse, Tensor? consumer)
    {
        IBackend proxy = DispatchProxy.Create<IBackend, CountingBackend>();
        CountingBackend counter = (CountingBackend)proxy;
        counter.Target = target;
        using Tensor y = MiniMaxH3Transformer.NormThenModulate(proxy, site.H, site.Weight, MiniMaxH3NormModulateSite.Eps, DType.F32,
            site.Shift, site.Scale, site.Index, consumer, fuse);
        return [.. counter.Calls];
    }

    /// <summary>Forwards every call to a real backend and records each method name, in order.</summary>
    public class CountingBackend : DispatchProxy
    {
        public IBackend Target { get; set; } = null!;

        public List<string> Calls { get; } = [];

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            Calls.Add(targetMethod!.Name);
            try
            {
                return targetMethod.Invoke(Target, args);
            }
            catch (TargetInvocationException ex) when (ex.InnerException is not null)
            {
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                throw;
            }
        }
    }
}

/// <summary>CUDA: the fused site (unit and 2.7e6 activations) and a tiny forward within the fixed bounds.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3NormModulateFusionCudaTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3NormModulateFusionCudaTests(ITestOutputHelper output) => _output = output;

    [CudaDeviceFact]
    public void FusedSiteIsWithinTheBoundOnCuda()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        MiniMaxH3NormModulateSite.AssertSite(cuda, large: false, _output, "CUDA");
        MiniMaxH3NormModulateSite.AssertSite(cuda, large: true, _output, "CUDA");
    }

    [CudaDeviceFact]
    public void FusedForwardIsWithinTheBoundOnCuda()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        MiniMaxH3NormModulateSite.AssertForward(cuda, MiniMaxH3TinyRoute.Dense, 1, _output, "CUDA");
        MiniMaxH3NormModulateSite.AssertForward(cuda, MiniMaxH3TinyRoute.Dense, 2, _output, "CUDA");
        MiniMaxH3NormModulateSite.AssertForward(cuda, MiniMaxH3TinyRoute.DenseTimestepRows, 2, _output, "CUDA");
    }
}

/// <summary>Vulkan: the fused site within the same bounds (its rows shader serves the F32 RMS norm with a row index).</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MiniMaxH3NormModulateFusionVulkanTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3NormModulateFusionVulkanTests(ITestOutputHelper output) => _output = output;

    [VulkanDeviceFact]
    public void FusedSiteIsWithinTheBoundOnVulkan()
    {
        using IBackend vulkan = GpuDevices.OpenVulkan();
        MiniMaxH3NormModulateSite.AssertSite(vulkan, large: false, _output, "Vulkan");
        MiniMaxH3NormModulateSite.AssertSite(vulkan, large: true, _output, "Vulkan");
    }
}
