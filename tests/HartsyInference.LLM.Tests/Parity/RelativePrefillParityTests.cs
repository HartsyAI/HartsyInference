using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Transformer;
using HartsyInference.Tests.Shared;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Check grouped decode and fused CUDA prefill against the host attention computation.</summary>
public sealed class RelativePrefillParityTests
{
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void GroupedPrefillMatchesCausalWindowsAndLongBiasTails()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        Check(cuda, rows: 67, prefix: 0, heads: 24, window: 0, extent: 37);
        Check(cuda, rows: 65, prefix: 1023, heads: 24, window: 1024, extent: 1024);
        Check(cuda, rows: 11, prefix: 1031, heads: 24, window: 0, extent: 1024);
        // 261 query heads require two launches over the same global scratch.
        Check(cuda, rows: 87, prefix: 12001, heads: 3, window: 0, extent: 1024);
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ResidentQueriesUseHostClippingAcrossWrappedPagesAndLogScaling()
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        using CpuBackend cpu = new();
        Compare(cpu, cuda, local: true, prefix: 2107, fallback: false);
        Compare(cpu, cuda, local: true, prefix: 2107, fallback: true);
        Compare(cpu, cuda, local: false, prefix: 8191, fallback: false);
    }

    [Theory]
    [InlineData(false, 512)]
    [InlineData(true, 2107)]
    public void LongDecodeHeadGroupsMatchSerialAttentionBitForBit(bool local, int prefix)
    {
        using CpuBackend cpu = new();
        Compare(cpu, null, local, prefix, fallback: false);
    }

    private static void Compare(CpuBackend cpu, CudaBackend? cuda, bool local, int prefix, bool fallback)
    {
        const int heads = 24, d = 128, r = 16;
        int rows = cuda is null ? 2 : 65;
        Inkling2Config config = new()
        {
            HiddenSize = 1, HeadDim = d, NumHeads = heads, KvHeads = 8, RelativeDim = r, Sliding = [local],
            Window = 1024, Extent = 1024, ConvSize = 4, ScaleFloor = 8192, ScaleAlpha = 0.1f,
            QkClip = 2.5f, RelativeClip = 1.5f, Epsilon = 1e-6f
        };
        Random random = new(42);
        void Fill(Span<float> data)
        {
            for (int i = 0; i < data.Length; i++) data[i] = 2 * random.NextSingle() - 1;
        }
        Tensor Matrix(int n, int m)
        {
            Tensor tensor = new(new TensorShape(n, m), DType.F32);
            Fill(tensor.AsSpan<float>());
            return tensor;
        }
        Dictionary<string, Tensor> weights = [];
        void Add(string name, int n, int m) => weights.Add($"blk.0.attn_{name}.weight", Matrix(n, m));
        int qWidth = config.QueryWidth, kvWidth = config.KvWidth;
        try
        {
            Add("q", qWidth, 1);
            Add("k", kvWidth, 1);
            Add("v", kvWidth, 1);
            Add("output", 1, qWidth);
            Add("gate", qWidth, 1);
            Add("q_clip", heads, d);
            Add("rel", heads * r, 1);
            Add("rel_clip", heads, r);
            Add("rel_bias", config.Extent, r);
            Add("sink_proj", heads, 1);
            Add("k_conv", kvWidth, config.ConvSize);
            Add("v_conv", kvWidth, config.ConvSize);
            Add("post_conv", 1, config.ConvSize);
            if (!local)
            {
                Add("k_conv_proj", config.KvHeads * config.ConvSize, 1);
                Add("v_conv_proj", config.KvHeads * config.ConvSize, 1);
            }
            Inkling2Attention attention = new(0, config, weights);
            using Inkling2Sequence.Visit state = new(config, local, prefix + rows, Inkling2Transformer.CudaChunkSize);
            for (int i = 0; i < prefix; i++) Fill(state.Append(i));
            using Tensor q = Matrix(rows, qWidth);
            using Tensor rel = Matrix(rows, heads * r);
            using Tensor k = Matrix(rows, kvWidth);
            using Tensor v = Matrix(rows, kvWidth);
            using Tensor sinks = Matrix(rows, heads);
            using Tensor gates = Matrix(rows, qWidth);
            using Tensor expected = new(q.Shape, DType.F32);
            if (cuda is null)
            {
                // A two-row call uses the serial path. Its first query cannot see the second token.
                using Tensor oneQ = new(new TensorShape(1, qWidth), DType.F32);
                using Tensor oneRel = new(new TensorShape(1, heads * r), DType.F32);
                q.AsReadOnlySpan<float>()[..qWidth].CopyTo(oneQ.AsSpan<float>());
                rel.AsReadOnlySpan<float>()[..(heads * r)].CopyTo(oneRel.AsSpan<float>());
                using Tensor oneK = k.SliceRows(0, 1);
                using Tensor oneV = v.SliceRows(0, 1);
                using Tensor oneSink = sinks.SliceRows(0, 1);
                using Tensor oneGate = gates.SliceRows(0, 1);
                using Tensor decoded = new(oneQ.Shape, DType.F32);
                attention.Attend(cpu, state, prefix, q, k, v, rel, sinks, gates, expected, default);
                attention.Attend(cpu, state, prefix, oneQ, oneK, oneV, oneRel, oneSink, oneGate, decoded, default);
                Assert.True(expected.AsReadOnlySpan<int>()[..qWidth].SequenceEqual(decoded.AsReadOnlySpan<int>()));
                return;
            }
            using Tensor residentQ = ProjectionOps.MakeResident(cuda, q);
            using Tensor residentRel = ProjectionOps.MakeResident(cuda, rel);
            using Tensor actual = new(q.Shape, DType.F32);
            Assert.True(GpuTransferHelper.HasCachedActivation(residentQ));
            Assert.True(GpuTransferHelper.HasCachedActivation(residentRel));
            if (fallback) cuda.TestFreeVramOverride = static () => 0;
            attention.Attend(cuda, state, prefix, residentQ, k, v, residentRel, sinks, gates, actual, default);
            cuda.TestFreeVramOverride = null;
            Assert.Equal(!fallback, GpuTransferHelper.HasCachedActivation(actual));
            attention.Attend(cpu, state, prefix, q, k, v, rel, sinks, gates, expected, default);
            ReadOnlySpan<float> want = expected.AsReadOnlySpan<float>(), got = actual.AsReadOnlySpan<float>();
            float worst = 0;
            for (int i = 0; i < want.Length; i++) worst = MathF.Max(worst, MathF.Abs(want[i] - got[i]));
            Assert.True(worst < 0.00001f, $"Worst absolute error {worst:G8} with prefix {prefix} and fallback {fallback}.");
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }

    private static void Check(CudaBackend cuda, int rows, int prefix, int heads, int window, int extent)
    {
        const int dim = 128, r = 16, group = 3;
        int width = heads / group * dim;
        Random random = new(891);
        Tensor Data(int n, int m)
        {
            Tensor tensor = new(new TensorShape(n, m), DType.F32);
            Span<float> span = tensor.AsSpan<float>();
            for (int i = 0; i < span.Length; i++) span[i] = 2 * random.NextSingle() - 1;
            return tensor;
        }

        using Tensor query = Data(rows, heads * dim);
        using Tensor relative = Data(rows, heads * r);
        using Tensor kv = Data(prefix + rows, 2 * width);
        using Tensor bias = Data(extent, r);
        using Tensor sink = Data(rows, heads);
        using Tensor gate = Data(rows, heads * dim);
        using Tensor output = new(query.Shape, DType.F32);
        for (int i = 0; i < rows * heads; i += 4) sink.AsSpan<float>()[i] = 9f;
        output.AsSpan<float>().Fill(99f);
        cuda.TestFreeVramOverride = static () => 0;
        Assert.False(cuda.TryRelativeAttentionPrefill(output, query, kv, relative, bias, sink, gate, window));
        Assert.Equal(99f, output.AsReadOnlySpan<float>()[0]);
        cuda.TestFreeVramOverride = null;
        Assert.True(cuda.TryRelativeAttentionPrefill(output, query, kv, relative, bias, sink, gate, window));
        ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>(), cache = kv.AsReadOnlySpan<float>();
        float[] scores = new float[prefix + rows];
        Span<float> sum = stackalloc float[dim];
        float scale = 1f / MathF.Sqrt(dim);
        ReadOnlySpan<float> gates = gate.AsReadOnlySpan<float>();
        float worst = 0;
        for (int index = 0; index < rows * heads; index++)
        {
            int position = prefix + index / heads, channel = index % heads / group * dim;
            int first = window == 0 ? 0 : Math.Max(0, position - window + 1);
            ReadOnlySpan<float> q = query.AsReadOnlySpan<float>().Slice(index * dim, dim);
            ReadOnlySpan<float> rel = relative.AsReadOnlySpan<float>().Slice(index * r, r);
            float extra = sink.AsReadOnlySpan<float>()[index], peak = extra;
            ReadOnlySpan<float> table = bias.AsReadOnlySpan<float>();
            for (int j = first; j <= position; j++)
            {
                int lag = position - j;
                float score = HostMath.Dot(q, cache.Slice(j * 2 * width + channel, dim)) * scale;
                if (lag < extent) score += HostMath.Dot(rel, table.Slice(lag * r, r));
                scores[j] = score;
                peak = MathF.Max(peak, score);
            }
            float total = MathF.Exp(extra - peak);
            sum.Clear();
            for (int j = first; j <= position; j++)
            {
                float p = MathF.Exp(scores[j] - peak);
                total += p;
                ReadOnlySpan<float> value = cache.Slice(j * 2 * width + width + channel, dim);
                for (int i = 0; i < dim; i++) sum[i] += p * value[i];
            }
            for (int i = 0; i < dim; i++)
            {
                int ix = index * dim + i;
                float expected = sum[i] / total / (1 + MathF.Exp(-gates[ix]));
                worst = MathF.Max(worst, MathF.Abs(expected - actual[ix]));
            }
        }
        Assert.True(worst < 0.00001f, $"Worst absolute error {worst:G8} with prefix {prefix} and window {window}.");
    }
}
