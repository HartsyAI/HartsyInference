using HartsyInference.Core.Configuration;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Latent;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

// The one-token text step past the selection budget as device work that is the same at every position: the row index comes from the
// device position buffer, and the step's three counts (the complete groups, the attended length, the group the row pools into) from small
// device buffers written before the step. The step graph captures it; an eager step runs the same work, so the two give the same bits.
public sealed partial class Qwen4Model
{
    /// <summary>Per backend, the selected step's device inputs, written before each step: the complete groups (I32 <c>[1]</c>, the indexer's
    /// visible count and the window merge's position), the attended length (I32 <c>[1]</c>), the pooled group's index (a position buffer),
    /// and the step's two rotary rows (<c>[2, rotary dim]</c> cos and sin: the row's position, then its group's first token) with the two
    /// constant position buffers that read them, in place of a rotary table of every position.</summary>
    private sealed class SelectionStepInputs
    {
        public required Tensor Limits, Lengths, HeadWeights, Cos, Sin;
        public required ulong GroupPos, RowRope, GroupRope;
    }

    private readonly Dictionary<IBackend, SelectionStepInputs> _selectionStep = new(ReferenceEqualityComparer.Instance);
    private readonly HashSet<IBackend> _selectionStepWritten = new(ReferenceEqualityComparer.Instance);

    /// <summary>Runs a one-token text step past the budget through <see cref="SelectedAttentionStep"/> where it can; false keeps the
    /// multi-row selection route for every step. <see cref="EngineKnobs.Qwen4DeviceSelectionStep"/> unless a test sets it.</summary>
    internal bool DeviceSelectionStep
    {
        get => _deviceSelectionStep ?? EngineKnobs.Qwen4DeviceSelectionStep.Value;
        set => _deviceSelectionStep = value;
    }

    private bool? _deviceSelectionStep;

    /// <summary>Attention layers that took <see cref="SelectedAttentionStep"/> (eager or recorded into a capture); tests read it.</summary>
    internal long DeviceSelectionSteps { get; private set; }

    /// <summary>True when <paramref name="cache"/>'s next one-token text step past the budget can take the device-position selection on
    /// <paramref name="be"/>: the selection runs on the device (not the exact mode's host route), its indexer is live and holds no M-RoPE
    /// positions, the step has no image offset, and the backend has the step kernels and a device position buffer.</summary>
    private bool SelectionStepEligible(IBackend be, Qwen4AttentionCache cache) =>
        DeviceSelectionStep && !HostSelection && cache.DeviceIndexerLive && !cache.HasRowPositions && _ropeDelta == 0 && be.SupportsIndexerStep && DevicePosFor(be) != 0;

    /// <summary>True when this step prepared the device selection on <paramref name="be"/> (<see cref="PrepareSelectionStep"/>) and
    /// <paramref name="cache"/> can take it: what a captured step past the budget needs.</summary>
    private bool SelectionStepReady(IBackend be, Qwen4AttentionCache cache) =>
        _selectionStepWritten.Contains(be) && SelectionStepEligible(be, cache) && cache.FitsOneMore;

    /// <summary>For a step at position <paramref name="p"/> past the budget on <paramref name="be"/>: room for the row and the step's device
    /// inputs written (once per backend and step).</summary>
    private void PrepareSelectionStep(IBackend be, Qwen4AttentionCache cache, int p)
    {
        cache.EnsureRoomForOne(be);
        if (!PagedStepAdmitted(be, cache)) return;
        if (!_selectionStepWritten.Add(be)) return;
        if (!_selectionStep.TryGetValue(be, out SelectionStepInputs? inputs))
        {
            int R = _cfg.RotaryDim;
            inputs = new SelectionStepInputs
            {
                Limits = new Tensor(new TensorShape(1), DType.I32), Lengths = new Tensor(new TensorShape(1), DType.I32),
                HeadWeights = new Tensor(new TensorShape(1, _cfg.IndexerHeads), DType.F32),
                Cos = new Tensor(new TensorShape(2, R), DType.F32), Sin = new Tensor(new TensorShape(2, R), DType.F32),
                GroupPos = be.AllocDevicePos(), RowRope = be.AllocDevicePos(), GroupRope = be.AllocDevicePos(),
            };
            be.ResidentAllocateKv(inputs.Limits);
            be.ResidentAllocateKv(inputs.Lengths);
            be.ResidentAllocateKv(inputs.Cos);
            be.ResidentAllocateKv(inputs.Sin);
            // The indexer sums its heads unweighted: one weight per head, on the device before any capture reads it.
            inputs.HeadWeights.AsSpan<float>().Fill(1f);
            be.PreloadWeights([inputs.HeadWeights]);
            // The rotations read row 0 (the row's position) and row 1 (its group's first token) of the step's two-row tables.
            be.WriteDevicePos(inputs.RowRope, 1, 0);
            be.WriteDevicePos(inputs.GroupRope, 2, 1);
            _selectionStep[be] = inputs;
        }
        int G = _cfg.IndexerCompressRatio, seen = p + 1, complete = seen / G, kept = Math.Min(_cfg.IndexerBudget / G, complete);
        WriteCount(be, inputs.Limits, complete);
        WriteCount(be, inputs.Lengths, kept * G + seen - complete * G);
        be.WriteDevicePos(inputs.GroupPos, p / G, p / G * G);
        WriteRopeRows(be, inputs, p, p / G * G);
    }

    /// <summary>The cos and sin rows of text positions <paramref name="row"/> and <paramref name="group"/>, as <see cref="EnsureRopeTable"/>
    /// computes a table row, into the step's two-row tables.</summary>
    private void WriteRopeRows(IBackend be, SelectionStepInputs inputs, int row, int group)
    {
        int R = _cfg.RotaryDim, half = R / 2;
        using Tensor cos = new(new TensorShape(2, R), DType.F32);
        using Tensor sin = new(new TensorShape(2, R), DType.F32);
        Span<float> c = cos.AsSpan<float>(), s = sin.AsSpan<float>();
        for (int j = 0; j < half; j++)
        {
            float invFreq = (float)(1.0 / Math.Pow(_cfg.RopeTheta, 2.0 * j / R));
            for (int r = 0; r < 2; r++)
            {
                float ang = (r == 0 ? row : group) * invFreq;
                c[r * R + j] = c[r * R + j + half] = MathF.Cos(ang);
                s[r * R + j] = s[r * R + j + half] = MathF.Sin(ang);
            }
        }
        be.CopyInto(inputs.Cos, cos);
        be.CopyInto(inputs.Sin, sin);
    }

    /// <summary>The attention of one text row past the budget with every count read on the device: the rotation and append at the
    /// position buffer's row, the row's indexer key and its group's pooled key (<see cref="Qwen4AttentionCache.AppendIndexerKeyAtDevicePosition"/>),
    /// the scores over every pooled slot masked to the complete groups, the best <c>budget / group</c> and the row's own group as the page
    /// table, and the paged decode reading its length from the device. Takes the projections <see cref="AttentionLayer"/> made.</summary>
    private Tensor SelectedAttentionStep(IBackend be, Qwen4AttentionCache cache, Tensor xT, Tensor qNorm, Tensor kNorm, Tensor vT, Tensor gateRows,
        int layer, string sa)
    {
        DeviceSelectionSteps++;
        Qwen4SelectionWeights w = _selection[layer];
        int G = _cfg.IndexerCompressRatio, Hq = _cfg.NumHeads, hd = _cfg.HeadDim, R = _cfg.RotaryDim, Hi = _cfg.IndexerHeads, Di = _cfg.IndexerHeadDim;
        int kept = _cfg.IndexerBudget / G;
        ulong devicePos = DevicePosFor(be);
        SelectionStepInputs inputs = _selectionStep[be];
        (Tensor cos, Tensor sin, Tensor limits, Tensor lengths, Tensor ones) = (inputs.Cos, inputs.Sin, inputs.Limits, inputs.Lengths, inputs.HeadWeights);
        using Tensor qRot = qNorm.IntoShape(new TensorShape(1, 1, Hq, hd));
        Tensor table;
        using (StageProfiler.Begin(be, StageName, "attn.select"))
        {
            be.Rotary(RotaryCall.DecodeStep(qRot, cos, sin, R, interleaved: false, inputs.RowRope));
            be.Rotary(RotaryCall.DecodeStep(kNorm, cos, sin, R, interleaved: false, inputs.RowRope));
            cache.AppendAtDevicePosition(be, kNorm, vT, null, devicePos);
            cache.AppendIndexerKeyAtDevicePosition(be, xT, w, devicePos, inputs.GroupPos, inputs.GroupRope, cos, sin);

            using Tensor queries = Project(be, xT, 1, Hi * Di, w.QueryProjection);
            using Tensor queryRows = queries.IntoShape(new TensorShape(Hi, Di));
            using Tensor normed = new(new TensorShape(Hi, Di), DType.F32);
            be.RmsNorm(normed, queryRows, w.QueryNorm, _cfg.RmsNormEps);
            // The rotation writes the view in place; the scores read that view.
            using Tensor rotated = normed.IntoShape(new TensorShape(1, 1, Hi, Di));
            be.Rotary(RotaryCall.DecodeStep(rotated, cos, sin, R, interleaved: false, inputs.RowRope));
            int slots = (int)cache.PooledKeys.Shape[0];
            using Tensor scores = new(new TensorShape(1, slots), DType.F32);
            using (Tensor q3 = rotated.IntoShape(new TensorShape(1, Hi, Di)))
                be.IndexerScores(scores, q3, new LatentSource(LatentEncoding.F32, cache.PooledKeys, null, slots, Di), ones, limits, null, 1f / MathF.Sqrt(Di));
            using Tensor topk = new(new TensorShape(1, kept), DType.I32);
            be.SparseTopK(topk, scores, limits, kept, 0);
            table = new Tensor(new TensorShape(1, kept + 1), DType.I32);
            be.MergeWindowTopK(table, topk, limits, 1);
        }
        using (table)
        {
            Tensor context = new(new TensorShape(1, Hq * hd), DType.F32);
            try
            {
                using Tensor q = qRot.IntoShape(new TensorShape(1, Hq, 1, hd));
                AttentionCall call = PagedStepCall(context, q, cache, table, lengths);
                using (StageProfiler.Begin(be, StageName, "attn.sparse")) be.Attention(in call);
            }
            catch
            {
                context.Dispose();
                throw;
            }
            return GateAndProject(be, context, gateRows, 1, Hq * hd, sa);
        }
    }

    /// <summary>The selected step's paged decode: the query row over the cache's pages in <paramref name="table"/> (the kept groups and the
    /// row's own group), its attended length read from the device I32 <paramref name="lengths"/>.</summary>
    private AttentionCall PagedStepCall(Tensor context, Tensor q, Qwen4AttentionCache cache, Tensor table, Tensor lengths)
    {
        int G = _cfg.IndexerCompressRatio, kept = _cfg.IndexerBudget / G;
        AttentionKvPages pages = new(table, G, (int)(cache.Keys.Shape[2] / G) - 1);
        // The host length only bounds the work: the most a row past the budget attends (the kept groups and a full own group).
        return AttentionCall.FromPagedDecodeWithLengths(context, q, cache.Keys, cache.Values, pages, [kept * G + G], causal: true,
            1f / MathF.Sqrt(_cfg.HeadDim)) with { DeviceSequenceLengths = lengths };
    }

    /// <summary>True when <paramref name="be"/> runs the selected step's paged decode on a kernel (<see cref="IBackend.AdmitsPagedAttention"/>,
    /// asked once per backend on stand-ins of the step's shapes); a head width no paged row takes keeps the multi-row route.</summary>
    private bool PagedStepAdmitted(IBackend be, Qwen4AttentionCache cache)
    {
        if (_pagedStepAdmitted.TryGetValue(be, out bool admitted)) return admitted;
        int Hq = _cfg.NumHeads, hd = _cfg.HeadDim, kept = _cfg.IndexerBudget / _cfg.IndexerCompressRatio;
        using Tensor context = new(new TensorShape(1, Hq * hd), DType.F32);
        using Tensor q = new(new TensorShape(1, Hq, 1, hd), DType.F32);
        using Tensor table = new(new TensorShape(1, kept + 1), DType.I32);
        using Tensor lengths = new(new TensorShape(1), DType.I32);
        admitted = be.AdmitsPagedAttention(PagedStepCall(context, q, cache, table, lengths));
        _pagedStepAdmitted[be] = admitted;
        return admitted;
    }

    private readonly Dictionary<IBackend, bool> _pagedStepAdmitted = new(ReferenceEqualityComparer.Instance);

    /// <summary>Writes <paramref name="value"/> into the device I32 <c>[1]</c> <paramref name="target"/>, keeping its buffer.</summary>
    private static void WriteCount(IBackend be, Tensor target, int value)
    {
        using Tensor host = new(new TensorShape(1), DType.I32);
        host.AsSpan<int>()[0] = value;
        be.CopyInto(target, host);
    }

    /// <summary>Frees the selected step's device inputs.</summary>
    private void ReleaseSelectionStepInputs()
    {
        foreach ((IBackend be, SelectionStepInputs inputs) in _selectionStep)
        {
            inputs.Limits.Dispose();
            inputs.Lengths.Dispose();
            inputs.Cos.Dispose();
            inputs.Sin.Dispose();
            be.FreeDevicePos(inputs.GroupPos);
            be.FreeDevicePos(inputs.RowRope);
            be.FreeDevicePos(inputs.GroupRope);
            be.FreeWeights([inputs.HeadWeights]);
            inputs.HeadWeights.Dispose();
        }
        _selectionStep.Clear();
        _selectionStepWritten.Clear();
    }
}
