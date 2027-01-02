using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Routing;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Models.Magi2;

/// <summary>Reference path for one MAGI-2 routing head. The caller owns the checkpoint.</summary>
internal sealed class Magi2RoutedHead
{
    private const int Experts = Magi2ExpertMatrix.ExpertsPerHead;
    private const int Width = Magi2ExpertMatrix.HeadWidth;
    private const int TopK = 8;
    private readonly ShardedSafeTensorSet _source;
    private readonly Magi2ExpertLayer _layer;
    private readonly string _weight;
    private readonly string _bias;
    private readonly int _head;
    private readonly int _index;

    internal Magi2RoutedHead(ShardedSafeTensorSet source, int layer, int head, bool packed, Magi2ExpertLayer? experts = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(head);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(head, Magi2ExpertMatrix.HeadCount);
        _source = source;
        _layer = experts ?? new Magi2ExpertLayer(source, layer, packed);
        _head = head;
        _index = layer;
        string prefix = $"block.layers.{layer}.mlp.moe_mlp.router.";
        _weight = prefix + "weight";
        _bias = prefix + "expert_bias";
        Magi2ExpertMatrix.Require(source, _weight, new TensorShape(Magi2ExpertMatrix.Slots, Width), DType.F32);
        Magi2ExpertMatrix.Require(source, _bias, new TensorShape(Magi2ExpertMatrix.Slots), DType.F32);
    }

    /// <summary>Route BF16 rows, run each selected expert once, and combine into BF16 rows.</summary>
    internal void Forward(IBackend backend, Tensor output, Tensor input, CancellationToken cancel = default,
        Action<int, Tensor>? observeIds = null, TensorReadAhead<Magi2ExpertRead>? reader = null, Magi2Residency? residency = null)
    {
        if (input.Shape.Rank != 2 || input.Shape[0] < 1 || input.Shape[1] != Width || output.Shape != input.Shape ||
            input.DType != DType.BF16 || output.DType != DType.BF16)
            throw new ArgumentException("MAGI-2 head input and output must be matching BF16 [tokens, 512] matrices.");

        using StageProfiler.Scope timing = StageProfiler.Enabled
            ? StageProfiler.Begin(backend, $"magi2.layer.{_index}", $"head.{_head}") : default;
        cancel.ThrowIfCancellationRequested();
        int count = checked((int)input.Shape[0]);
        int pairs = checked(count * TopK);
        using Tensor rows = new(input.Shape, DType.F32);
        backend.CastToF32(rows, input);
        using Tensor ids = new(new TensorShape(count, TopK), DType.I32);
        using Tensor scores = new(ids.Shape, DType.F32);
        Route(backend, ids, scores, rows);
        observeIds?.Invoke(_head, ids);
        using Tensor counts = new(new TensorShape(Experts), DType.I32);
        using Tensor offsets = new(new TensorShape(Experts + 1), DType.I32);
        using Tensor tokens = new(new TensorShape(pairs), DType.I32);
        using Tensor slots = new(ids.Shape, DType.I32);
        backend.MoeBuildDispatch(counts, offsets, tokens, slots, ids, Experts);
        backend.OffloadActivation(offsets);
        backend.OffloadActivation(tokens);
        ReadOnlySpan<int> starts = offsets.AsReadOnlySpan<int>();
        using Tensor results = new(new TensorShape(pairs, Width), DType.F32);
        if (residency is not null)
        {
            backend.OffloadActivation(ids);
            residency.Begin(_index, _head, _layer, ids.AsReadOnlySpan<int>());
        }
        IBackend Runner(int expert) => residency?.Runner(expert, backend) ?? backend;
        bool completed = false;
        try
        {
            for (int expert = 0; expert < Experts; expert++)
            {
                int start = starts[expert];
                int length = starts[expert + 1] - start;
                if (length == 0)
                    continue;

                cancel.ThrowIfCancellationRequested();
                IBackend runner = Runner(expert);
                if (reader is { Pending: false } && residency?.Find(expert) is null)
                    reader.Start(_layer.GateRead(_head, expert, runner));
                using Tensor indices = tokens.SliceRows(start, length);
                using Tensor gathered = new(new TensorShape(length, Width), DType.F32);
                backend.GatherRows(gathered, rows, indices);
                using Tensor batch = new(gathered.Shape, DType.BF16);
                backend.CastToBf16(batch, gathered);
                using Tensor projected = new(batch.Shape, DType.BF16);
                Magi2ExpertRead? pending = null;
                if (reader is not null && residency?.Find(expert) is null)
                {
                    int next = expert + 1;
                    while (next < Experts && (starts[next] == starts[next + 1] || residency?.Find(next) is not null))
                        next++;
                    if (next < Experts)
                        pending = _layer.GateRead(_head, next, Runner(next));
                }
                if (runner != backend)
                    backend.OffloadActivation(batch);
                _layer.Forward(runner, projected, batch, _head, expert, cancel, reader, pending, residency?.Find(expert));
                if (runner != backend)
                    runner.OffloadActivation(projected);
                // Reuse the gather buffer. Scatter on the combine backend so every expert stays in one result bank.
                backend.CastToF32(gathered, projected);
                backend.ScatterRowsGeneric(results, gathered, start);
            }
            completed = true;
        }
        finally
        {
            residency?.End(completed);
        }

        cancel.ThrowIfCancellationRequested();
        using Tensor combined = new(output.Shape, DType.F32);
        backend.MoeCombine(combined, results, slots, scores, TopK, accumulate: false);
        backend.CastToBf16(output, combined);
    }

    /// <summary>Return local expert ids and unbiased combine weights for F32 rows.</summary>
    internal void Route(IBackend backend, Tensor ids, Tensor scores, Tensor rows)
    {
        if (rows.Shape.Rank != 2 || rows.Shape[0] < 1 || rows.Shape[1] != Width || rows.DType != DType.F32 ||
            ids.Shape != new TensorShape(rows.Shape[0], TopK) || scores.Shape != ids.Shape ||
            ids.DType != DType.I32 || scores.DType != DType.F32)
            throw new ArgumentException("Expected F32 [tokens, 512] rows and I32/F32 [tokens, 8] routes.");

        long offset = (long)_head * Experts * sizeof(float);
        using Tensor gate = _source.ReadCopy(_weight, offset * Width, new TensorShape(Experts, Width));
        using Tensor bias = _source.ReadCopy(_bias, offset, new TensorShape(Experts));
        using Tensor logits = new(new TensorShape(rows.Shape[0], Experts), DType.F32);
        backend.Linear(logits, rows, gate, null);
        backend.MoeRoute(ids, scores, logits, new MoeRouteArgs(Experts, TopK, MoeRouteScoring.Sigmoid), bias);
        backend.OffloadActivation(scores);
        Normalize(scores.AsSpan<float>());
    }

    /// <summary>The denominator has a floor, whereas the backend's RenormEpsilon is additive.</summary>
    internal static void Normalize(Span<float> scores)
    {
        if (scores.Length % TopK != 0)
            throw new ArgumentException("Incomplete MAGI-2 routing row.", nameof(scores));
        for (int i = 0; i < scores.Length; i += TopK)
        {
            Span<float> row = scores.Slice(i, TopK);
            float sum = 0;
            foreach (float score in row)
                sum += score;
            float denominator = MathF.Max(sum, 1e-12f);
            for (int j = 0; j < row.Length; j++)
                row[j] = row[j] / denominator * 5.16f;
        }
    }
}
