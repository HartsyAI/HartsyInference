using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.TrellisV2;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>Grog3D's two geometry flows and its texture flow, stage by stage, against upstream's own torch modules (<c>tools/parity/grog3d_flow_reference.py tiny</c>, float32 on the CPU, random weights at a
/// small width and depth, committed as <c>Fixtures/grog3d_flow_tiny.safetensors</c>): the packed view context, the voxel features of the point Perceiver, the adapter residual and the velocity. The
/// reference ran with stand-ins for flash_attn and xformers (named in the script); the real checkpoints are not part of this test.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DFlowParityTests
{
    private const double ContextBound = 1e-6, StateBound = 1e-5, ResidualBound = 1e-5, VelocityBound = 1e-5;
    internal const int Resolution = 4;

    private static readonly Trellis2PointConditioningConfig Conditioning = new()
    {
        PointChannels = 32, PointHeads = 2, PerceiverBlocks = 2, QueryFrequencies = 3, ResidualBlocks = 1, ConditioningWidth = 16, AdapterRank = 12,
        CameraChannels = 16, CameraHiddenChannels = 24,
    };

    private readonly ITestOutputHelper _output;

    public Grog3DFlowParityTests(ITestOutputHelper output) => _output = output;

    internal static Trellis2FlowConfig Config(bool dense, int inChannels, int outChannels, int resolution = Resolution) => new()
    {
        Dense = dense, Resolution = resolution, InChannels = inChannels, OutChannels = outChannels, ModelChannels = 64, CondChannels = 32, NumBlocks = 2, NumHeads = 2,
        MlpRatio = 2.0, PointConditioning = Conditioning,
    };

    [Fact]
    public void StructureFlow_MatchesUpstream_AtEveryStage()
    {
        using Fixture fixture = Fixture.Open("ss");
        using Trellis2FlowWeights weights = fixture.Weights(Config(true, 2, 2));
        using CpuBackend backend = new();
        using Trellis2SparseStructureFlow flow = new(weights);
        (Tensor context, Tensor state, Tensor residual) = fixture.Stages(backend, weights, Resolution);
        using Tensor c = context, s = state, r = residual;
        Compare("ss context", context, fixture["ss.ref.context"], ContextBound);
        Compare("ss voxel features", state, fixture["ss.ref.state"], StateBound);
        Compare("ss residual", residual, fixture["ss.ref.residual"], ResidualBound);

        using Tensor velocity = flow.Forward(backend, fixture["ss.in.x"], fixture["ss.in.t"].AsReadOnlySpan<float>()[0], context, null, [residual]);

        Compare("ss velocity", velocity, fixture["ss.ref.velocity"], VelocityBound);
    }

    [Fact]
    public void WithoutThePointResidual_TheVelocityIsNotUpstreams()
    {
        using Fixture fixture = Fixture.Open("ss");
        using Trellis2FlowWeights weights = fixture.Weights(Config(true, 2, 2));
        using CpuBackend backend = new();
        using Trellis2SparseStructureFlow flow = new(weights);
        (Tensor context, Tensor state, Tensor residual) = fixture.Stages(backend, weights, Resolution);
        using Tensor c = context, s = state, r = residual;

        using Tensor none = new(residual.Shape, DType.F32);   // a zero residual: the adapter's contribution taken out
        none.AsSpan<float>().Clear();
        using Tensor velocity = flow.Forward(backend, fixture["ss.in.x"], fixture["ss.in.t"].AsReadOnlySpan<float>()[0], context, null, [none]);

        Assert.True(MaxAbs(velocity, fixture["ss.ref.velocity"]) > 100 * VelocityBound, "the adapter residual must change the velocity");
    }

    [Fact]
    public void AFlowWithAPointBranch_RefusesAMissingOrMisshapenResidual()
    {
        using Fixture fixture = Fixture.Open("ss");
        using Trellis2FlowWeights weights = fixture.Weights(Config(true, 2, 2));
        using CpuBackend backend = new();
        using Trellis2SparseStructureFlow flow = new(weights);
        (Tensor context, Tensor state, Tensor residual) = fixture.Stages(backend, weights, Resolution);
        using Tensor c = context, s = state, r = residual;
        float t = fixture["ss.in.t"].AsReadOnlySpan<float>()[0];
        Assert.Throws<ArgumentException>(() => flow.Forward(backend, fixture["ss.in.x"], t, context, null, null));
        Assert.Throws<ArgumentException>(() => flow.Forward(backend, fixture["ss.in.x"], t, context, null, []));
        Assert.Throws<ArgumentException>(() => flow.Forward(backend, fixture["ss.in.x"], t, context, null, [residual, residual]));
        using Tensor wrong = new(new TensorShape(1, residual.Shape[1] - 1, residual.Shape[2]), DType.F32);
        Assert.Throws<ArgumentException>(() => flow.Forward(backend, fixture["ss.in.x"], t, context, null, [wrong]));
    }

    [Fact]
    public void ThePerceiver_StopsWhenCancelled()
    {
        using Fixture fixture = Fixture.Open("ss");
        using Trellis2FlowWeights weights = fixture.Weights(Config(true, 2, 2));
        using CpuBackend backend = new();
        Trellis2PointPerceiver perceiver = new(weights, Resolution);
        int[] counts = [.. fixture["ss.in.lengths"].AsReadOnlySpan<float>().ToArray().Select(v => (int)v)];
        using CancellationTokenSource cancelled = new();
        cancelled.Cancel();
        Assert.Throws<OperationCanceledException>(() => perceiver.Encode(backend, fixture["ss.in.points"].AsReadOnlySpan<float>(), counts, cancelled.Token));
    }

    [Fact]
    public void GeometryFlow_MatchesUpstream_AtEveryStage()
    {
        using Fixture fixture = Fixture.Open("geo");
        using Trellis2FlowWeights weights = fixture.Weights(Config(false, 3, 3));
        using CpuBackend backend = new();
        using Trellis2SlatFlow flow = new(weights);
        int[] coords = fixture.Coords();
        (Tensor context, Tensor state, Tensor residual) = fixture.Stages(backend, weights, Resolution, coords);
        using Tensor c = context, s = state, r = residual;
        Compare("geo context", context, fixture["geo.ref.context"], ContextBound);
        Compare("geo voxel features", state, fixture["geo.ref.state"], StateBound);
        Compare("geo residual", residual, fixture["geo.ref.residual"], ResidualBound);
        using Tensor x = fixture["geo.in.x"].Reshape(new TensorShape(1, coords.Length / 4, 3));

        using Tensor velocity = flow.Forward(backend, x, coords, fixture["geo.in.t"].AsReadOnlySpan<float>()[0], context, null, [residual]);

        Compare("geo velocity", velocity, fixture["geo.ref.velocity"], VelocityBound);
    }

    [Fact]
    public void TextureFlow_MatchesUpstream_AtEveryStage()
    {
        using Fixture fixture = Fixture.Open("tex");
        using Trellis2FlowWeights weights = fixture.Weights(Config(false, 6, 3));
        using CpuBackend backend = new();
        using Trellis2TextureFlow flow = new(weights);
        int[] coords = fixture.Coords();
        int n = coords.Length / 4;
        (Tensor context, Tensor state, Tensor residual) = fixture.Stages(backend, weights, Resolution, coords);
        using Tensor c = context, s = state, r = residual;
        Compare("tex context", context, fixture["tex.ref.context"], ContextBound);
        Compare("tex voxel features", state, fixture["tex.ref.state"], StateBound);
        Compare("tex residual", residual, fixture["tex.ref.residual"], ResidualBound);
        using Tensor x = fixture["tex.in.x"].Reshape(new TensorShape(1, n, 3)), concat = fixture["tex.in.concat"].Reshape(new TensorShape(1, n, 3));

        using Tensor velocity = flow.Forward(backend, x, concat, coords, fixture["tex.in.t"].AsReadOnlySpan<float>()[0], context, null, [residual]);

        Compare("tex velocity", velocity, fixture["tex.ref.velocity"], VelocityBound);
    }

    [Fact]
    public void ANullView_GetsNoCameraOffset_AndAnActiveOneDoes()
    {
        using Fixture fixture = Fixture.Open("geo");
        using Trellis2FlowWeights weights = fixture.Weights(Config(false, 3, 3));
        using CpuBackend backend = new();
        Trellis2ViewContext view = new(weights);
        Tensor tokens = fixture["geo.in.cond"];
        int views = (int)tokens.Shape[0], count = (int)tokens.Shape[1], width = (int)tokens.Shape[2];

        using Tensor packed = view.Pack(backend, tokens, fixture["geo.in.camera_tokens"]);

        ReadOnlySpan<float> source = tokens.AsReadOnlySpan<float>(), result = packed.AsReadOnlySpan<float>();
        Assert.Equal(views * count * width, result.Length);
        int last = (views - 1) * count * width;
        Assert.True(result.Slice(last, count * width).SequenceEqual(source.Slice(last, count * width)), "the all-zero view must stay zero");
        Assert.False(result[..(count * width)].SequenceEqual(source[..(count * width)]), "an active view must be offset by its camera embedding");
    }

    [Fact]
    public void AKeepMask_DropsTheMaskedTokens_AndNothingElse()
    {
        using Fixture fixture = Fixture.Open("geo");
        using Trellis2FlowWeights weights = fixture.Weights(Config(false, 3, 3));
        using CpuBackend backend = new();
        Trellis2ViewContext view = new(weights);
        Tensor tokens = fixture["geo.in.cond"];
        int views = (int)tokens.Shape[0], count = (int)tokens.Shape[1], width = (int)tokens.Shape[2];
        bool[] keep = [.. Enumerable.Range(0, views * count).Select(i => i % 3 != 0)];

        using Tensor all = view.Pack(backend, tokens, fixture["geo.in.camera_tokens"]);
        using Tensor some = view.Pack(backend, tokens, fixture["geo.in.camera_tokens"], keep);

        Assert.Equal(keep.Count(k => k), (int)some.Shape[1]);
        int row = 0;
        for (int i = 0; i < keep.Length; i++)
        {
            if (keep[i])
            {
                Assert.True(all.AsReadOnlySpan<float>().Slice(i * width, width).SequenceEqual(some.AsReadOnlySpan<float>().Slice(row++ * width, width)));
            }
        }
    }

    [Fact]
    public void ThePerceiverIsTheSameWhateverTheChunkSize()
    {
        using Fixture fixture = Fixture.Open("ss");
        using Trellis2FlowWeights weights = fixture.Weights(Config(true, 2, 2));
        using CpuBackend backend = new();
        float[] points = fixture["ss.in.points"].AsReadOnlySpan<float>().ToArray();
        int[] counts = [.. fixture["ss.in.lengths"].AsReadOnlySpan<float>().ToArray().Select(v => (int)v)];

        using Tensor whole = new Trellis2PointPerceiver(weights, Resolution).Encode(backend, points, counts);
        using Tensor chunked = new Trellis2PointPerceiver(weights, Resolution, chunkPoints: 5).Encode(backend, points, counts);

        Assert.True(MaxAbs(whole, chunked) < 1e-6, $"chunking changed the features by {MaxAbs(whole, chunked):E2}");
    }

    private void Compare(string stage, Tensor actual, Tensor expected, double bound)
    {
        Assert.Equal(expected.ElementCount, actual.ElementCount);
        double max = MaxAbs(actual, expected);
        _output.WriteLine($"{stage}: max abs diff {max:E2} (bound {bound:E1}), values {actual.ElementCount}");
        Assert.True(max <= bound, $"{stage}: max abs diff {max:E2} exceeds {bound:E1}");
    }

    private static double MaxAbs(Tensor a, Tensor b)
    {
        ReadOnlySpan<float> x = a.AsReadOnlySpan<float>(), y = b.AsReadOnlySpan<float>();
        double max = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double d = Math.Abs(x[i] - y[i]);
            if (!(d <= max))
            {
                max = double.IsNaN(d) ? double.PositiveInfinity : d;
            }
        }

        return max;
    }

    /// <summary>One flow's tensors of the fixture: its weights (the <c>p.w.</c> entries under their checkpoint names) and everything else under its full name.</summary>
    internal sealed class Fixture : IDisposable
    {
        private readonly string _prefix;
        private readonly Dictionary<string, Tensor> _all;
        private readonly SafeTensorsLoader _loader;

        private Fixture(string prefix, Dictionary<string, Tensor> all, SafeTensorsLoader loader)
        {
            _prefix = prefix;
            _all = all;
            _loader = loader;
        }

        internal Tensor this[string name] => _all[name];

        internal static Fixture Open(string prefix)
        {
            SafeTensorsLoader loader = new();
            loader.Load(Path.Combine(AppContext.BaseDirectory, "Grog3D", "Fixtures", "grog3d_flow_tiny.safetensors"));
            Dictionary<string, Tensor> all = [];
            foreach (string key in loader.Descriptors.Keys)
            {
                if (key.StartsWith(prefix + ".", StringComparison.Ordinal))
                {
                    all[key] = loader.GetTensor(key);
                }
            }

            return new Fixture(prefix, all, loader);
        }

        internal Trellis2FlowWeights Weights(Trellis2FlowConfig config)
        {
            string weightPrefix = _prefix + ".w.";
            Dictionary<string, Tensor> tensors = [];
            foreach (KeyValuePair<string, Tensor> entry in _all)
            {
                if (entry.Key.StartsWith(weightPrefix, StringComparison.Ordinal) && !entry.Key.Contains("rope_phases", StringComparison.Ordinal))
                {
                    tensors[entry.Key[weightPrefix.Length..]] = entry.Value;
                }
            }

            return Trellis2FlowWeights.FromTensors(config, tensors);
        }

        /// <summary>The cells of the sparse flows: <c>[N * 4]</c> batch, z, y, x.</summary>
        internal int[] Coords() => [.. _all[_prefix + ".in.coords"].AsReadOnlySpan<float>().ToArray().Select(v => (int)v)];

        /// <summary>The packed context, the voxel features of the flow's tokens and the first adapter's residual. For a dense flow the tokens are every cell; for a sparse one, the cells of
        /// <paramref name="coords"/>. The caller owns the three tensors.</summary>
        internal (Tensor Context, Tensor State, Tensor Residual) Stages(IBackend backend, Trellis2FlowWeights weights, int resolution, int[]? coords = null)
        {
            Trellis2ViewContext view = new(weights);
            Trellis2PointPerceiver perceiver = new(weights, resolution);
            backend.PreloadWeights(view.EnumerateWeights());
            backend.PreloadWeights(perceiver.EnumerateWeights());
            Tensor cond = _all[_prefix + ".in.cond"];
            Tensor packed = view.Pack(backend, cond, _all[_prefix + ".in.camera_tokens"]);
            Tensor context = packed;
            int[] counts = [.. _all[_prefix + ".in.lengths"].AsReadOnlySpan<float>().ToArray().Select(v => (int)v)];
            using Tensor cells = perceiver.Encode(backend, _all[_prefix + ".in.points"].AsReadOnlySpan<float>(), counts);
            Tensor state = cells;
            if (coords is not null)
            {
                int width = (int)cells.Shape[1], n = coords.Length / 4;
                state = new Tensor(new TensorShape(n, width), DType.F32);
                for (int i = 0; i < n; i++)
                {
                    int cell = (coords[i * 4 + 1] * resolution + coords[i * 4 + 2]) * resolution + coords[i * 4 + 3];
                    cells.AsReadOnlySpan<float>().Slice(cell * width, width).CopyTo(state.AsSpan<float>().Slice(i * width, width));
                }
            }
            else
            {
                state = new Tensor(cells.Shape, DType.F32);
                cells.AsReadOnlySpan<float>().CopyTo(state.AsSpan<float>());
            }

            Tensor residual = perceiver.Residual(backend, state, 0);
            return (context, state, residual);
        }

        public void Dispose()
        {
            _loader.Dispose();   // the tensors view the mapped file
        }
    }
}
