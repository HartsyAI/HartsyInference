using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>
/// The per-voxel point branch of a point-conditioned flow (upstream's <c>PerceiverVoxelPointAggregator</c> and the adapters of <c>VoxelPointResidual</c>): the packed points of each voxel
/// <c>[P, 31]</c> are projected to the Perceiver width, and the voxel's query (a linear of the sinusoidal features of its cell centre) cross-attends to them through
/// pre-norm blocks (<c>nn.MultiheadAttention</c> plus a GELU MLP). A voxel without points gets zeros. A small adapter (LayerNorm, Linear, SiLU, Linear, SiLU, Linear, none with a
/// bias) then turns the voxel features into the residual added to a flow's tokens before a block.
/// <para>Voxels are independent, so they are processed in chunks that bound the working set (a scene holds up to a million points, which at 1024 channels would not fit as
/// one context); the per-voxel attention is a host loop over the chunk's keys, a tiny share of the work next to the linears. The weights are borrowed from
/// <see cref="Trellis2FlowWeights"/>, which must outlive this object.</para>
/// <para>Non-commercial: Grog3D, whose point-conditioned flow this is, is released under the FAIR Noncommercial Research License; a flow built on this type is for research use, not for a hosted service.</para>
/// </summary>
public sealed class Trellis2PointPerceiver
{
    private const float NormEps = 1e-5f;
    private const float AdapterNormEps = 1e-6f;

    private readonly Trellis2PointConditioningConfig _config;
    private readonly int _resolution;
    private readonly int _modelChannels;
    private readonly Trellis2FlowWeights _weights;
    private readonly int _chunkPoints;
    private readonly (Tensor Weight, Tensor Bias)[][] _projections;   // per Perceiver block: the query, key and value rows of attn.in_proj, sliced once

    /// <summary>Reads the branch of <paramref name="weights"/> (a flow config with <see cref="Trellis2FlowConfig.PointConditioning"/>) for a lattice of <paramref name="resolution"/>³ cells.</summary>
    /// <param name="chunkPoints">The most points one chunk of voxels holds (a voxel with more is its own chunk); the working set is a few of these times the width.</param>
    public Trellis2PointPerceiver(Trellis2FlowWeights weights, int resolution, int chunkPoints = 32768)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _config = weights.Config.PointConditioning ?? throw new ArgumentException("The flow has no point-conditioning branch.", nameof(weights));
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(resolution, 0);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(chunkPoints, 0);
        _weights = weights;
        _resolution = resolution;
        _modelChannels = weights.Config.ModelChannels;
        _chunkPoints = chunkPoints;
        // The slices are views of the file's tensors; making them here, once, means a backend that keeps weights on a device uploads each slice once and not once per chunk.
        int width = _config.PointChannels;
        _projections = new (Tensor, Tensor)[_config.PerceiverBlocks][];
        for (int b = 0; b < _projections.Length; b++)
        {
            string name = $"point_conditioning.aggregator.cross_blocks.{b}.attn.";
            Tensor inW = weights[name + "in_proj_weight"], inB = weights[name + "in_proj_bias"];
            _projections[b] = [.. Enumerable.Range(0, 3).Select(part => (inW.SliceRows((long)part * width, width), inB.SliceRows((long)part * width, width)))];
        }
    }

    /// <summary>The tensors the branch reads, for <c>IBackend.PreloadWeights</c> and <c>FreeWeights</c>: the slices of each block's fused projection, not the fused tensor.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (KeyValuePair<string, Tensor> entry in _weights.Tensors)
        {
            if (entry.Key.StartsWith("point_conditioning.", StringComparison.Ordinal) && !entry.Key.Contains(".attn.in_proj_", StringComparison.Ordinal))
            {
                yield return entry.Value;
            }
        }

        foreach ((Tensor weight, Tensor bias)[] block in _projections)
        {
            foreach ((Tensor weight, Tensor bias) in block)
            {
                yield return weight;
                yield return bias;
            }
        }
    }

    /// <summary>The voxel features <c>[R³, PointChannels]</c> of <paramref name="points"/> (<c>[P, 31]</c> values, voxels in flat x-major order, each voxel's points together)
    /// with <paramref name="counts"/> (<c>[R³]</c>) points per voxel; voxels without points are zero. The caller owns the result. Cancellation is checked before each chunk and each
    /// Perceiver block; the per-voxel attention of a block (a host loop) is not interrupted.</summary>
    public Tensor Encode(IBackend backend, ReadOnlySpan<float> points, ReadOnlySpan<int> counts, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        int cells = _resolution * _resolution * _resolution, width = _config.PointChannels;
        if (counts.Length != cells)
        {
            throw new ArgumentException($"Expected {cells} voxel counts for a {_resolution}³ lattice; got {counts.Length}.", nameof(counts));
        }

        long total = 0;
        foreach (int c in counts)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(c);
            total += c;
        }

        if (points.Length != total * Trellis2PointConditioningConfig.PointFeatureChannels)
        {
            throw new ArgumentException($"The counts add up to {total} points of {Trellis2PointConditioningConfig.PointFeatureChannels} values; got {points.Length} values.", nameof(points));
        }

        Tensor result = new(new TensorShape(cells, width), DType.F32);
        try
        {
            result.AsSpan<float>().Clear();
            if (total == 0)
            {
                return result;
            }

            using Tensor queries = QueryEmbedding(backend);
            Span<float> output = result.AsSpan<float>();
            ReadOnlySpan<float> queryRows = queries.AsReadOnlySpan<float>();
            int channels = Trellis2PointConditioningConfig.PointFeatureChannels;
            foreach ((int[] voxels, long start, int count) in PlanChunks(counts))
            {
                cancellationToken.ThrowIfCancellationRequested();
                EncodeChunk(backend, points.Slice((int)(start * channels), count * channels), voxels, counts, queryRows, output, cancellationToken);
            }

            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    // Occupied voxels in chunks of at most _chunkPoints points; a chunk's points are contiguous because an empty voxel owns none.
    private List<(int[] Voxels, long Start, int Count)> PlanChunks(ReadOnlySpan<int> counts)
    {
        List<(int[], long, int)> chunks = [];
        List<int> voxels = [];
        long chunkStart = 0, prefix = 0;
        int chunkCount = 0;
        for (int v = 0; v < counts.Length; v++)
        {
            int c = counts[v];
            if (c > 0)
            {
                if (voxels.Count > 0 && chunkCount + c > _chunkPoints)
                {
                    chunks.Add(([.. voxels], chunkStart, chunkCount));
                    voxels.Clear();
                    chunkCount = 0;
                }

                if (voxels.Count == 0)
                {
                    chunkStart = prefix;
                }

                voxels.Add(v);
                chunkCount += c;
            }

            prefix += c;
        }

        if (voxels.Count > 0)
        {
            chunks.Add(([.. voxels], chunkStart, chunkCount));
        }

        return chunks;
    }

    /// <summary>The residual <c>[1, N, ModelChannels]</c> of adapter <paramref name="index"/> for <paramref name="state"/> (<c>[N, PointChannels]</c>: the voxel features of the tokens,
    /// in token order). The caller owns the result.</summary>
    public Tensor Residual(IBackend backend, Tensor state, int index)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(state);
        if ((uint)index >= (uint)_config.ResidualBlocks)
        {
            throw new ArgumentOutOfRangeException(nameof(index), index, $"The flow has {_config.ResidualBlocks} point adapters.");
        }

        if (state.Shape.Rank != 2 || state.Shape[1] != _config.PointChannels)
        {
            throw new ArgumentException($"Voxel features must be [N, {_config.PointChannels}]; got {state.Shape}.", nameof(state));
        }

        long n = state.Shape[0];
        string p = $"point_conditioning.block_adapters.{index}.";
        using Tensor normed = new(state.Shape, DType.F32);
        backend.LayerNormNoAffine(normed, state, AdapterNormEps);
        // Rounding the final projection also changes the residual added to the flow.
        using F32ProjectionScope projections = new(backend);
        using Tensor first = new(new TensorShape(n, _config.ConditioningWidth), DType.F32);
        backend.Linear(first, normed, _weights[p + "1.weight"], null);
        using Tensor firstActive = new(first.Shape, DType.F32);
        backend.Silu(firstActive, first);
        using Tensor second = new(new TensorShape(n, _config.AdapterRank), DType.F32);
        backend.Linear(second, firstActive, _weights[p + "3.weight"], null);
        using Tensor secondActive = new(second.Shape, DType.F32);
        backend.Silu(secondActive, second);
        Tensor residual = new(new TensorShape(1, n, _modelChannels), DType.F32);
        backend.Linear(residual, secondActive, _weights[p + "5.weight"], null);
        return residual;
    }

    // The queries of every cell: Linear(cat(c, sin(c * 2^k), cos(c * 2^k))) of the cell centre c in [-1, 1], the backend's Fourier embedding with the coordinates kept
    // (features of axis a and octave k at a * K + k after the three coordinates, sines then cosines).
    private Tensor QueryEmbedding(IBackend backend)
    {
        int r = _resolution, cells = r * r * r;
        FourierEmbedSpec spec = new(3, _config.QueryFrequencies, true);
        using Tensor centres = new(new TensorShape(cells, 3), DType.F32);
        Span<float> c = centres.AsSpan<float>();
        Span<float> axis = r <= 1024 ? stackalloc float[r] : new float[r];
        for (int i = 0; i < r; i++)
        {
            axis[i] = 2f * (i + 0.5f) / r - 1f;
        }

        int cell = 0;
        for (int x = 0; x < r; x++)
        {
            for (int y = 0; y < r; y++)
            {
                for (int z = 0; z < r; z++, cell++)
                {
                    c[cell * 3] = axis[x];
                    c[cell * 3 + 1] = axis[y];
                    c[cell * 3 + 2] = axis[z];
                }
            }
        }

        using Tensor features = new(new TensorShape(cells, spec.Width), DType.F32);
        backend.FourierEmbed(features, centres, spec);
        Tensor queries = new(new TensorShape(cells, _config.PointChannels), DType.F32);
        backend.Linear(queries, features, _weights["point_conditioning.aggregator.query_embedding.linear.weight"],
            _weights["point_conditioning.aggregator.query_embedding.linear.bias"]);
        return queries;
    }

    // One chunk of occupied voxels: its points through the input projection, then every Perceiver block over the chunk's voxel tokens.
    private void EncodeChunk(IBackend backend, ReadOnlySpan<float> chunkPoints, int[] voxels, ReadOnlySpan<int> counts, ReadOnlySpan<float> queryRows, Span<float> output,
        CancellationToken cancellationToken)
    {
        int width = _config.PointChannels, m = voxels.Length, pointCount = chunkPoints.Length / Trellis2PointConditioningConfig.PointFeatureChannels;
        string a = "point_conditioning.aggregator.";
        int[] lengths = new int[m];
        for (int i = 0; i < m; i++)
        {
            lengths[i] = counts[voxels[i]];
        }

        using Tensor raw = new(new TensorShape(pointCount, Trellis2PointConditioningConfig.PointFeatureChannels), DType.F32);
        chunkPoints.CopyTo(raw.AsSpan<float>());
        using Tensor context = new(new TensorShape(pointCount, width), DType.F32);
        backend.Linear(context, raw, _weights[a + "input_projection.weight"], null);

        Tensor tokens = new(new TensorShape(m, width), DType.F32);
        Span<float> start = tokens.AsSpan<float>();
        for (int i = 0; i < m; i++)
        {
            queryRows.Slice(voxels[i] * width, width).CopyTo(start.Slice(i * width, width));
        }

        try
        {
            for (int b = 0; b < _config.PerceiverBlocks; b++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Tensor next = Block(backend, b, tokens, context, lengths);
                tokens.Dispose();
                tokens = next;
            }

            ReadOnlySpan<float> done = tokens.AsReadOnlySpan<float>();
            for (int i = 0; i < m; i++)
            {
                done.Slice(i * width, width).CopyTo(output.Slice(voxels[i] * width, width));
            }
        }
        finally
        {
            tokens.Dispose();
        }
    }

    // CrossAttnBlock: q + out_proj(attention(norm_q(q), norm_kv(ctx))), then + mlp(norm_mlp(.)). Consumes nothing; returns a new tensor.
    private Tensor Block(IBackend backend, int index, Tensor q, Tensor context, int[] lengths)
    {
        int width = _config.PointChannels, m = (int)q.Shape[0];
        string b = $"point_conditioning.aggregator.cross_blocks.{index}.";
        (Tensor Weight, Tensor Bias)[] qkv = _projections[index];

        using Tensor qNormed = new(q.Shape, DType.F32);
        backend.LayerNorm(qNormed, q, _weights[b + "norm_q.weight"], _weights[b + "norm_q.bias"], NormEps);
        using Tensor query = new(q.Shape, DType.F32);
        backend.Linear(query, qNormed, qkv[0].Weight, qkv[0].Bias);
        using Tensor kvNormed = new(context.Shape, DType.F32);
        backend.LayerNorm(kvNormed, context, _weights[b + "norm_kv.weight"], _weights[b + "norm_kv.bias"], NormEps);
        using Tensor key = new(context.Shape, DType.F32);
        // The number of points in a chunk must not change the precision of its keys and values.
        backend.LinearF32Input(key, kvNormed, qkv[1].Weight, qkv[1].Bias);
        using Tensor value = new(context.Shape, DType.F32);
        backend.LinearF32Input(value, kvNormed, qkv[2].Weight, qkv[2].Bias);

        using Tensor attended = new(q.Shape, DType.F32);
        PerVoxelAttention(query.AsReadOnlySpan<float>(), key.AsReadOnlySpan<float>(), value.AsReadOnlySpan<float>(), lengths, attended.AsSpan<float>());
        using Tensor projected = new(q.Shape, DType.F32);
        backend.Linear(projected, attended, _weights[b + "attn.out_proj.weight"], _weights[b + "attn.out_proj.bias"]);
        Tensor afterAttention = new(q.Shape, DType.F32);
        backend.Add(afterAttention, q, projected);

        using Tensor mlpNormed = new(q.Shape, DType.F32);
        backend.LayerNorm(mlpNormed, afterAttention, _weights[b + "norm_mlp.weight"], _weights[b + "norm_mlp.bias"], NormEps);
        using Tensor hidden = new(new TensorShape(m, 4L * width), DType.F32);
        backend.Linear(hidden, mlpNormed, _weights[b + "mlp.0.weight"], _weights[b + "mlp.0.bias"]);
        using Tensor activated = new(hidden.Shape, DType.F32);
        backend.GeluErf(activated, hidden);
        using Tensor mlpOut = new(q.Shape, DType.F32);
        backend.Linear(mlpOut, activated, _weights[b + "mlp.2.weight"], _weights[b + "mlp.2.bias"]);
        Tensor result = new(q.Shape, DType.F32);
        backend.Add(result, afterAttention, mlpOut);
        afterAttention.Dispose();
        return result;
    }

    // One query per voxel against that voxel's keys, softmax(q.k / sqrt(headDim)) per head, over the packed rows of key and value.
    private void PerVoxelAttention(ReadOnlySpan<float> query, ReadOnlySpan<float> key, ReadOnlySpan<float> value, int[] lengths, Span<float> output)
    {
        int heads = _config.PointHeads, width = _config.PointChannels, headDim = width / heads;
        float scale = 1f / MathF.Sqrt(headDim);
        long[] starts = new long[lengths.Length + 1];
        for (int i = 0; i < lengths.Length; i++)
        {
            starts[i + 1] = starts[i] + lengths[i];
        }

        float[] queryArray = query.ToArray(), keyArray = key.ToArray(), valueArray = value.ToArray(), result = new float[output.Length];
        int longest = Math.Max(1, lengths.Max());
        Parallel.For(0, lengths.Length, () => new float[longest], (voxel, _, scores) =>
        {
            int n = lengths[voxel];
            long first = starts[voxel];
            for (int h = 0; h < heads; h++)
            {
                int offset = h * headDim;
                int qBase = voxel * width + offset;
                float max = float.NegativeInfinity;
                for (int i = 0; i < n; i++)
                {
                    int kBase = (int)((first + i) * width) + offset;
                    float dot = 0f;
                    for (int d = 0; d < headDim; d++)
                    {
                        dot += queryArray[qBase + d] * keyArray[kBase + d];
                    }

                    scores[i] = dot * scale;
                    max = MathF.Max(max, scores[i]);
                }

                float sum = 0f;
                for (int i = 0; i < n; i++)
                {
                    scores[i] = MathF.Exp(scores[i] - max);
                    sum += scores[i];
                }

                for (int d = 0; d < headDim; d++)
                {
                    float acc = 0f;
                    for (int i = 0; i < n; i++)
                    {
                        acc += scores[i] * valueArray[(int)((first + i) * width) + offset + d];
                    }

                    result[qBase + d] = acc / sum;
                }
            }

            return scores;
        }, _ => { });
        result.CopyTo(output);
    }
}
