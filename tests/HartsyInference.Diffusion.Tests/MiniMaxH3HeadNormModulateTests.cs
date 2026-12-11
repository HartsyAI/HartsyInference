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

/// <summary>The bounds of the MiniMax-H3 output heads' fused final norm and modulate (one <see cref="IBackend.NormModulate"/> per
/// head) against the shared norm plus separate modulate ops, fixed before the first run. A row's error is
/// <c>max |y − ref| / max |ref|</c> over the row; a tensor's error is its worst row.</summary>
internal static class MiniMaxH3HeadNormModulateBounds
{
    /// <summary>One head's modulated rows against the F64 oracle.</summary>
    public const double Site = 2e-6;

    /// <summary>One head's modulated rows, fused against the unfused ops on the same backend.</summary>
    public const double SitePair = 2e-6;

    /// <summary>A whole tiny forward, fused against unfused (<c>numerics.h3HeadNormModulate=false</c>).</summary>
    public const double Forward = 1e-5;
}

/// <summary>One head's inputs at H3's real width: a stream of <see cref="SourceRows"/> rows, the head's <see cref="Rows"/> rows from
/// <see cref="Start"/>, a six-row modulation table read at <see cref="SingleRow"/> or per token, and an F64 oracle of
/// <c>rmsnorm(x)·w·(1+scale) + shift</c>.</summary>
internal sealed class MiniMaxH3HeadSite : IDisposable
{
    public const int Width = 5376, SourceRows = 64, Start = 8, Rows = 48, ModRows = 6, SingleRow = 3;
    public const float Eps = 1e-5f;

    private readonly float[] _h, _w, _scale, _shift;
    private readonly int[] _index;

    /// <param name="large">Rows of mixed magnitude reaching 2.7e6, as H3's residual stream does on real weights.</param>
    public MiniMaxH3HeadSite(bool large, int seed = 23)
    {
        Random rng = new(seed);
        _h = new float[SourceRows * Width];
        for (int i = 0; i < _h.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2 - 1);
            _h[i] = !large ? v : (i % Width) % 97 == 0 ? v * 2.7e6f : v * MathF.Pow(10f, 3 + (float)rng.NextDouble() * 3);
        }
        _w = Fill(rng, Width, 0.5, 1.5);
        _scale = Fill(rng, ModRows * Width, -0.5, 0.5);
        _shift = Fill(rng, ModRows * Width, -1, 1);
        _index = new int[Rows];
        for (int r = 0; r < Rows; r++) _index[r] = rng.Next(ModRows);
        Source = Make(new TensorShape(SourceRows, Width), _h);
        Weight = Make(new TensorShape(Width), _w);
        Scale = Make(new TensorShape(ModRows, Width), _scale);
        Shift = Make(new TensorShape(ModRows, Width), _shift);
        Index = new Tensor(new TensorShape(Rows), DType.I32);
        _index.AsSpan().CopyTo(Index.AsSpan<int>());
    }

    public Tensor Source { get; }
    public Tensor Weight { get; }
    public Tensor Scale { get; }
    public Tensor Shift { get; }
    public Tensor Index { get; }

    /// <summary>One head through the transformer's helper: fused (the norm inside the modulate), or the shared norm then the
    /// unfused modulate, as <c>FinalLayer</c> arranges them.</summary>
    public float[] Run(IBackend backend, bool fuse, bool indexed)
    {
        using Tensor modulated = new(new TensorShape(Rows, Width), DType.F32);
        Tensor? indices = indexed ? Index : null;
        if (fuse)
        {
            MiniMaxH3Transformer.HeadModulate(backend, modulated, Source, Start, Weight, Eps, Shift, Scale, SingleRow, indices);
        }
        else
        {
            using Tensor normed = new(Source.Shape, DType.F32);
            backend.RmsNorm(normed, Source, Weight, Eps);
            MiniMaxH3Transformer.HeadModulate(backend, modulated, normed, Start, null, Eps, Shift, Scale, SingleRow, indices);
        }
        backend.Sync();
        return modulated.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>The head's rows in F64.</summary>
    public double[] Oracle(bool indexed)
    {
        double[] y = new double[Rows * Width];
        for (int r = 0; r < Rows; r++)
        {
            int src = (Start + r) * Width;
            double sumSq = 0;
            for (int d = 0; d < Width; d++) sumSq += (double)_h[src + d] * _h[src + d];
            double factor = 1.0 / Math.Sqrt(sumSq / Width + Eps);
            int m = indexed ? _index[r] : SingleRow;
            for (int d = 0; d < Width; d++)
            {
                y[r * Width + d] = _h[src + d] * factor * _w[d] * (1.0 + _scale[m * Width + d]) + _shift[m * Width + d];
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

    public static double RowError(float[] a, float[] b, int width) => RowError(a, Array.ConvertAll(b, v => (double)v), width);

    public void Dispose()
    {
        Source.Dispose();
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

    /// <summary>Asserts one backend's head, single-row and per-token: fused against the oracle and against the unfused ops.</summary>
    public static void AssertSite(IBackend backend, bool large, ITestOutputHelper output, string label)
    {
        using MiniMaxH3HeadSite site = new(large);
        foreach (bool indexed in new[] { false, true })
        {
            double[] oracle = site.Oracle(indexed);
            float[] fused = site.Run(backend, fuse: true, indexed);
            float[] pair = site.Run(backend, fuse: false, indexed);
            double fusedErr = RowError(fused, oracle, Width), pairErr = RowError(pair, oracle, Width);
            double fusedVsPair = RowError(fused, pair, Width);
            int differing = 0;
            for (int i = 0; i < fused.Length; i++) if (BitConverter.SingleToInt32Bits(fused[i]) != BitConverter.SingleToInt32Bits(pair[i])) differing++;
            output.WriteLine($"{label} {(large ? "large (2.7e6)" : "unit")} {(indexed ? "per-token" : "single-row")}: fused vs F64 {fusedErr:E3}, "
                + $"unfused vs F64 {pairErr:E3}, fused vs unfused {fusedVsPair:E3}, {differing} of {fused.Length} elements differ in bits");
            Assert.True(fusedErr <= MiniMaxH3HeadNormModulateBounds.Site, $"fused vs F64 {fusedErr} exceeds {MiniMaxH3HeadNormModulateBounds.Site}");
            Assert.True(fusedVsPair <= MiniMaxH3HeadNormModulateBounds.SitePair, $"fused vs unfused {fusedVsPair} exceeds {MiniMaxH3HeadNormModulateBounds.SitePair}");
        }
    }

    /// <summary>A tiny forward with the head fusion on and off; asserts the outputs within the forward bound.</summary>
    public static void AssertForward(IBackend backend, MiniMaxH3TinyRoute route, ITestOutputHelper output, string label)
    {
        using MiniMaxH3TinyForward forward = new(route);
        float[] fused = RunForward(forward, backend, fuse: true);
        float[] pair = RunForward(forward, backend, fuse: false);
        double err = RowError(fused, pair, fused.Length);
        bool identical = fused.AsSpan().SequenceEqual(pair);
        output.WriteLine($"{label} {route}: fused vs unfused {err:E3} over {fused.Length} outputs{(identical ? ", bit-identical" : "")}");
        Assert.True(err <= MiniMaxH3HeadNormModulateBounds.Forward, $"forward fused vs unfused {err} exceeds {MiniMaxH3HeadNormModulateBounds.Forward}");
    }

    private static float[] RunForward(MiniMaxH3TinyForward forward, IBackend backend, bool fuse)
    {
        using IDisposable scope = KnobProfile.Create("h3-head-norm-modulate-ab").With(EngineKnobs.H3HeadNormModulate, fuse).Push();
        (Tensor video, Tensor audio) = forward.Run(backend, shard: null);
        backend.Sync();
        using (video)
        using (audio)
        {
            return [.. video.AsReadOnlySpan<float>(), .. audio.AsReadOnlySpan<float>()];
        }
    }
}

/// <summary>CPU: the fused head within the fixed bounds, and the launches it saves.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3HeadNormModulateTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3HeadNormModulateTests(ITestOutputHelper output) => _output = output;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FusedHeadIsWithinTheBoundOnCpu(bool large)
    {
        using CpuBackend cpu = new();
        MiniMaxH3HeadSite.AssertSite(cpu, large, _output, "CPU");
    }

    [Theory]
    [InlineData(MiniMaxH3TinyRoute.Dense)]
    [InlineData(MiniMaxH3TinyRoute.DenseTimestepRows)]
    [InlineData(MiniMaxH3TinyRoute.Chunked)]
    public void FusedForwardIsWithinTheBoundOnCpu(MiniMaxH3TinyRoute route)
    {
        using CpuBackend cpu = new();
        MiniMaxH3HeadSite.AssertForward(cpu, route, _output, "CPU");
    }

    /// <summary>The video and audio heads as <c>FinalLayer</c> runs them. Unfused: one shared norm, then per head a slice plus either
    /// the single-row modulate (two more slices, an add and the broadcast affine) or the per-token NormModulate. Fused: per head a
    /// slice and one NormModulate.</summary>
    [Theory]
    [InlineData(false, 11)]
    [InlineData(true, 5)]
    public void FusedHeadsLaunchFewerOps(bool indexed, int unfusedLaunches)
    {
        using CpuBackend cpu = new();
        using MiniMaxH3HeadSite site = new(large: false);
        string[] fused = Launches(cpu, site, fuse: true, indexed);
        string[] unfused = Launches(cpu, site, fuse: false, indexed);
        _output.WriteLine($"{(indexed ? "per-token" : "single-row")}: fused [{string.Join(", ", fused)}]; unfused [{string.Join(", ", unfused)}]");
        Assert.Equal(new[] { "SliceRows", "NormModulate", "SliceRows", "NormModulate" }, fused);
        Assert.Equal(unfusedLaunches, unfused.Length);
        Assert.Equal("RmsNorm", unfused[0]);
    }

    private static string[] Launches(IBackend target, MiniMaxH3HeadSite site, bool fuse, bool indexed)
    {
        IBackend proxy = DispatchProxy.Create<IBackend, CountingBackend>();
        CountingBackend counter = (CountingBackend)proxy;
        counter.Target = target;
        Tensor? indices = indexed ? site.Index : null;
        using Tensor video = new(new TensorShape(MiniMaxH3HeadSite.Rows, MiniMaxH3HeadSite.Width), DType.F32);
        using Tensor audio = new(new TensorShape(MiniMaxH3HeadSite.Rows, MiniMaxH3HeadSite.Width), DType.F32);
        if (fuse)
        {
            MiniMaxH3Transformer.HeadModulate(proxy, video, site.Source, 0, site.Weight, MiniMaxH3HeadSite.Eps, site.Shift, site.Scale, 1, indices);
            MiniMaxH3Transformer.HeadModulate(proxy, audio, site.Source, 16, site.Weight, MiniMaxH3HeadSite.Eps, site.Shift, site.Scale, 1, indices);
        }
        else
        {
            using Tensor normed = new(site.Source.Shape, DType.F32);
            proxy.RmsNorm(normed, site.Source, site.Weight, MiniMaxH3HeadSite.Eps);
            MiniMaxH3Transformer.HeadModulate(proxy, video, normed, 0, null, MiniMaxH3HeadSite.Eps, site.Shift, site.Scale, 1, indices);
            MiniMaxH3Transformer.HeadModulate(proxy, audio, normed, 16, null, MiniMaxH3HeadSite.Eps, site.Shift, site.Scale, 1, indices);
        }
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

/// <summary>CUDA: the fused head (unit and 2.7e6 activations, single-row and per-token) and a tiny forward within the fixed bounds.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3HeadNormModulateCudaTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3HeadNormModulateCudaTests(ITestOutputHelper output) => _output = output;

    [CudaDeviceFact]
    public void FusedHeadIsWithinTheBoundOnCuda()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        MiniMaxH3HeadSite.AssertSite(cuda, large: false, _output, "CUDA");
        MiniMaxH3HeadSite.AssertSite(cuda, large: true, _output, "CUDA");
    }

    [CudaDeviceFact]
    public void FusedForwardIsWithinTheBoundOnCuda()
    {
        using IBackend cuda = GpuDevices.OpenCuda();
        MiniMaxH3HeadSite.AssertForward(cuda, MiniMaxH3TinyRoute.Dense, _output, "CUDA");
        MiniMaxH3HeadSite.AssertForward(cuda, MiniMaxH3TinyRoute.DenseTimestepRows, _output, "CUDA");
    }
}

/// <summary>Vulkan: the fused head within the same bounds.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MiniMaxH3HeadNormModulateVulkanTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3HeadNormModulateVulkanTests(ITestOutputHelper output) => _output = output;

    [VulkanDeviceFact]
    public void FusedHeadIsWithinTheBoundOnVulkan()
    {
        using IBackend vulkan = GpuDevices.OpenVulkan();
        MiniMaxH3HeadSite.AssertSite(vulkan, large: false, _output, "Vulkan");
        MiniMaxH3HeadSite.AssertSite(vulkan, large: true, _output, "Vulkan");
    }
}
