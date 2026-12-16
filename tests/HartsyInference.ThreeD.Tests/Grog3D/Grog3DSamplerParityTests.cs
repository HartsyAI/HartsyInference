using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Sampling;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The sampler Grog3D shares with TRELLIS.2 (<c>grog3d/inference/sampler.py</c>, Euler steps with interval guidance and a rescale of the guided x0) against upstream's own
/// code on a small smooth flow (<c>tools/parity/grog3d_points_reference.py sampler</c>), dense and as a sparse row list, plus the release's presets and the structure-to-lattice step
/// of <c>pipeline.geo_tokens</c>.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DSamplerParityTests
{
    private static readonly FlowSamplerParams Params = new()
    {
        Steps = 5, GuidanceStrength = 4.0f, GuidanceRescale = 0.6f, IntervalLow = 0.35, IntervalHigh = 0.9, RescaleT = 3.0,
    };

    private readonly ITestOutputHelper _output;

    public Grog3DSamplerParityTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void TheSchedule_MatchesUpstream()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_sampler_tiny.safetensors");
        double[] pairs = f.Doubles("schedule");

        double[] ours = RectifiedFlowSampler.Schedule(Params.Steps, Params.RescaleT);

        for (int i = 0; i < Params.Steps; i++)
        {
            Assert.Equal(pairs[i * 2], ours[i], 1e-12);
            Assert.Equal(pairs[i * 2 + 1], ours[i + 1], 1e-12);
        }
    }

    [Fact]
    public void ADenseSample_MatchesUpstream_WithIntervalGuidanceAndRescale()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_sampler_tiny.safetensors");
        using CpuBackend backend = new();
        using Tensor noise = Copy(f.Tensor("dense.noise"));
        float conditionMean = f.Floats("dense.cond").Average();

        using Tensor sample = RectifiedFlowSampler.Sample(backend, noise, Params, Model(f, conditionMean, channelsFirst: true));

        Compare("dense sample", sample.AsReadOnlySpan<float>(), f.Floats("dense.sample"));
    }

    [Fact]
    public void ASparseRowList_MatchesUpstream_WithoutRescale()
    {
        using Grog3DFixtureFile f = Grog3DFixtureFile.Open("grog3d_sampler_tiny.safetensors");
        using CpuBackend backend = new();
        using Tensor noise = Copy(f.Tensor("flat.noise"));
        float conditionMean = f.Floats("dense.cond").Average();
        FlowSamplerParams plain = Params with { GuidanceRescale = 0f };

        using Tensor sample = RectifiedFlowSampler.Sample(backend, noise, plain, Model(f, conditionMean, channelsFirst: false));

        Compare("sparse sample", sample.AsReadOnlySpan<float>(), f.Floats("flat.sample"));
    }

    [Fact]
    public void TheReleasePresets_AreTheOnesOfConfigPy()
    {
        Assert.Equal((12, 7.5f, 0.7f, 0.6, 1.0, 5.0), Tuple(Grog3DRelease.StructureSampler));
        Assert.Equal((12, 7.5f, 0.5f, 0.6, 1.0, 3.0), Tuple(Grog3DRelease.GeometrySampler));
        Assert.Equal((12, 3.0f, 0.0f, 0.6, 0.9, 3.0), Tuple(Grog3DRelease.TextureSampler));
        Assert.Equal(32, Grog3DRelease.ShapeLatentMean.Length);
        Assert.Equal(32, Grog3DRelease.ShapeLatentStd.Length);
        Assert.Equal(0.781296f, Grog3DRelease.ShapeLatentMean[0]);
        Assert.Equal(5.405691f, Grog3DRelease.ShapeLatentStd[31]);
    }

    [Fact]
    public void TheStructure_BecomesTheOccupiedCellsOfTheGeometryLattice_LikeGeoTokens()
    {
        // upstream: argwhere(max_pool3d((logits > 0), 2) > 0.5), cells in ascending x, y, z order
        const int source = 8, target = 4;
        Random random = new(5);
        float[] logits = new float[source * source * source];
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] = random.NextDouble() < 0.07 ? 1f : -1f;
        }

        int[] coords = Trellis2Cascade.OccupiedVoxels(logits, source, target);

        List<int> expected = [];
        for (int x = 0; x < target; x++)
        {
            for (int y = 0; y < target; y++)
            {
                for (int z = 0; z < target; z++)
                {
                    bool any = false;
                    for (int dx = 0; dx < 2; dx++)
                    {
                        for (int dy = 0; dy < 2; dy++)
                        {
                            for (int dz = 0; dz < 2; dz++)
                            {
                                any |= logits[((x * 2 + dx) * source + y * 2 + dy) * source + z * 2 + dz] > 0f;
                            }
                        }
                    }

                    if (any)
                    {
                        expected.AddRange([0, x, y, z]);
                    }
                }
            }
        }

        Assert.NotEmpty(expected);
        Assert.Equal(expected, coords);
    }

    private static (int, float, float, double, double, double) Tuple(FlowSamplerParams p)
        => (p.Steps, p.GuidanceStrength, p.GuidanceRescale, p.IntervalLow, p.IntervalHigh, p.RescaleT);

    private static Tensor Copy(Tensor source)
    {
        Tensor copy = new(source.Shape, DType.F32);
        source.AsReadOnlySpan<float>().CopyTo(copy.AsSpan<float>());
        return copy;
    }

    /// <summary>The test flow of the reference: <c>tanh(x A + b + 0.7 t / 1000 + 0.9 mean(cond))</c> over the channel axis, with the null condition's mean 0.</summary>
    private static RectifiedFlowSampler.Predict Model(Grog3DFixtureFile f, float conditionMean, bool channelsFirst)
    {
        float[] a = f.Floats("dense.a"), b = f.Floats("dense.b");
        const int channels = 3;
        return (x, tModel, conditional) =>
        {
            Tensor v = new(x.Shape, DType.F32);
            ReadOnlySpan<float> input = x.AsReadOnlySpan<float>();
            Span<float> output = v.AsSpan<float>();
            float shift = tModel / 1000f * 0.7f + (conditional ? conditionMean : 0f) * 0.9f;
            int rows = input.Length / channels;
            for (int row = 0; row < rows; row++)
            {
                for (int c = 0; c < channels; c++)
                {
                    float sum = b[c] + shift;
                    for (int k = 0; k < channels; k++)
                    {
                        sum += (channelsFirst ? input[k * rows + row] : input[row * channels + k]) * a[k * channels + c];
                    }

                    output[channelsFirst ? c * rows + row : row * channels + c] = MathF.Tanh(sum);
                }
            }

            return v;
        };
    }

    private void Compare(string name, ReadOnlySpan<float> actual, float[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double max = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
        }

        _output.WriteLine($"{name}: max abs diff {max:E2} over {expected.Length} values");
        Assert.True(max < 5e-6, $"{name}: max abs diff {max:E2}");
    }
}
