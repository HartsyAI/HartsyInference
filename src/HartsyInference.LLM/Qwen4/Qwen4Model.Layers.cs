using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using static HartsyInference.LLM.Qwen4.Qwen4Host;

namespace HartsyInference.LLM.Qwen4;

public sealed partial class Qwen4Model
{
    /// <summary>Most query rows a step attends through the decode-with-lengths call; a longer call (a prefill) attends a compact copy of
    /// the cache with the causal or selection mask.</summary>
    private const int DecodeAttentionRows = 8;

    /// <summary>The device-position decode's numerics: F32 throughout, with the grouped decode kernel's fast exponential granted.</summary>
    private static readonly AttentionNumerics FastExpDecode = new() { FastExp = true };

    /// <summary>Dense causal attention with the query gate and partial rotary, where the sparse indexer's selection is an additive mask of
    /// <c>-∞</c> on every key a query does not see (docs/ATTENTION_CONTRACT.md §4). The <paramref name="T"/> rows are the new positions;
    /// the keys and values of the earlier positions are the layer's device cache (<see cref="Qwen4AttentionCache"/>), and the new ones are
    /// appended to it in place. While the selection keeps every complete group (up to the indexer budget) the visibility is the causal one,
    /// so a decode step attends the cache directly and nothing is read on the host; past the budget the host indexer builds the mask from
    /// the hidden rows, as before. <paramref name="positions"/> is the new rows' axis-major M-RoPE positions (<c>[3 · T]</c>), or null for
    /// text positions. Takes ownership of <paramref name="h"/> (<c>[T, d]</c>) and returns the output <c>[T, d]</c>.</summary>
    private Tensor AttentionLayer(Tensor h, int T, int layer, Qwen4DecodeState st, int[]? positions = null)
    {
        IBackend be = _layerBackends[layer];
        string sa = Prefix + $"layers.{layer}.self_attn.";
        int Hq = _cfg.NumHeads, Hkv = _cfg.NumKvHeads, hd = _cfg.HeadDim, R = _cfg.RotaryDim, d = _d;
        Qwen4AttentionCache cache = st.Layers[layer].Attention!;
        int P = cache.Count, total = P + T;
        bool allVisible = cache.AllVisible(total - 1);

        using Tensor xT = h;
        StageProfiler.Scope qkvScope = StageProfiler.Begin(be, StageName, "attn.qkv");
        // The three projections of one input as one group: a backend that shares the activation's preprocessing does it once.
        using Tensor qgFlat = new(new TensorShape(T, Hq * 2 * hd), DType.F32);
        using Tensor kFlat = new(new TensorShape(T, Hkv * hd), DType.F32);
        using Tensor vT = new(new TensorShape(T, Hkv * hd), DType.F32);
        be.LinearMulti(xT, [new LinearOp(qgFlat, _m[sa + "q_proj.weight"], null), new LinearOp(kFlat, _m[sa + "k_proj.weight"], null),
            new LinearOp(vT, _m[sa + "v_proj.weight"], null)]);
        using Tensor qgRows = qgFlat.IntoShape(new TensorShape(T * Hq, 2 * hd));   // per head: query, then gate
        using Tensor qRows = new(new TensorShape(T * Hq, hd), DType.F32);
        using Tensor gateRows = new(new TensorShape(T * Hq, hd), DType.F32);
        be.SliceLastDim(qRows, qgRows, 0);
        be.SliceLastDim(gateRows, qgRows, hd);
        using Tensor kRows = kFlat.IntoShape(new TensorShape(1, T, Hkv, hd));

        using Tensor qNorm = new(new TensorShape(T * Hq, hd), DType.F32);
        using Tensor kNorm = new(new TensorShape(1, T, Hkv, hd), DType.F32);
        be.RmsNorm(qNorm, qRows, _tensors[sa + "q_norm.weight"], _cfg.RmsNormEps);
        be.RmsNorm(kNorm, kRows, _tensors[sa + "k_norm.weight"], _cfg.RmsNormEps);
        qkvScope.Dispose();

        // A one-token text step while every key is visible reads its position from the device: the rotation, the append and the attention
        // are then the same device work at every position (a captured step replays it).
        // A text row after an image rotates at its position (the row index plus the image's offset, from its own device buffer).
        bool textStep = positions is not null && _ropeDelta != 0 && T == 1 && positions[0] == P + _ropeDelta;
        ulong devicePos = T == 1 && (positions is null || textStep) && allVisible && _devicePosRow == P ? DevicePosFor(be) : 0;
        ulong ropePos = !textStep || devicePos == 0 ? devicePos : WrittenRopePos(be);
        if (devicePos != 0 && ropePos != 0 && cache.FitsOneMore && _ropeFull.TryGetValue(be, out (Tensor Cos, Tensor Sin) table)
            && table.Cos.Shape[0] > P + (textStep ? _ropeDelta : 0))
        {
            using Tensor qRot1 = qNorm.IntoShape(new TensorShape(1, 1, Hq, hd));
            using (StageProfiler.Begin(be, StageName, "attn.rope_append"))
            {
                be.Rotary(RotaryCall.DecodeStep(qRot1, table.Cos, table.Sin, R, interleaved: false, ropePos));
                be.Rotary(RotaryCall.DecodeStep(kNorm, table.Cos, table.Sin, R, interleaved: false, ropePos));
                cache.AppendAtDevicePosition(be, kNorm, vT, xT, devicePos, textStep ? positions : null);
            }
            using Tensor q1 = qRot1.IntoShape(new TensorShape(1, Hq, 1, hd));
            using Tensor ctx1 = new(new TensorShape(1, Hq, 1, hd), DType.F32);
            using (StageProfiler.Begin(be, StageName, "attn.decode_dev"))
            {
                // The grouped decode kernel's fast exponential is measured for this model (Qwen4DeviceDecodeAttentionCudaTests), not for others.
                be.Attention(AttentionCall.FromFlashAttentionDev(ctx1, q1, cache.Keys, cache.Values, total, causal: true, qOffset: P,
                    1f / MathF.Sqrt(hd), devicePos, softcap: 0f, slidingWindow: 0) with { Numerics = FastExpDecode });
            }
            // One head-major query row is the token-major context row.
            using StageProfiler.Scope outScope = StageProfiler.Begin(be, StageName, "attn.out");
            return GateAndProject(be, ctx1.IntoShape(new TensorShape(1, Hq * hd)), gateRows, 1, Hq * hd, sa);
        }

        // Past the budget a one-token text step selects with its counts on the device, the same work at every step (a captured step replays it).
        // Only the decode step that wrote the position buffers for row P takes it (an unprepared one-row pass reads host positions).
        if (T == 1 && !allVisible && positions is null && _devicePosRow == P && SelectionStepReady(be, cache))
            return SelectedAttentionStep(be, cache, xT, qNorm, kNorm, vT, gateRows, layer, sa);

        // Rotary at the absolute positions P..P+T-1 (or the M-RoPE phases); the tables are shared by the layers of this step on one backend.
        (Tensor cosT, Tensor sinT) = RopeTables(be, P, T, positions);
        using Tensor qRot = qNorm.IntoShape(new TensorShape(1, T, Hq, hd));
        be.Rotary(RotaryCall.TokenMajor(qRot, cosT, sinT, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, R));
        be.Rotary(RotaryCall.TokenMajor(kNorm, cosT, sinT, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf, R));

        // The selection needs an indexer from the first call past the budget on; it takes every earlier row then, once.
        float scale = 1f / MathF.Sqrt(hd);
        if (!allVisible)
        {
            using StageProfiler.Scope live = StageProfiler.Begin(be, StageName, "attn.indexer_live");
            if (HostSelection) cache.MakeIndexerLive();
            else if (!cache.IndexerLive) cache.MakeDeviceIndexerLive(be, _selection[layer]);
            else if (!cache.DeviceIndexerLive) throw new InvalidOperationException("The sequence's selection runs on the host; it cannot move to the device.");
        }
        cache.Append(be, kNorm, vT, T, allVisible ? xT : null, positions);
        if (!allVisible && !HostSelection)
            return SelectedAttention(be, cache, xT, qRot, gateRows, cosT, sinT, P, T, layer, scale, positions, sa);

        // The rotated queries; a declined paged call hands them back in a new tensor of the same shape.
        Tensor queries = qRot;
        if (allVisible && !HostSelection && T >= DensePagedMinRows && !be.Device.IsCpu && EngineKnobs.Qwen4DensePaged.Value
            && DensePagedPass(be, P, T) is not { Admitted: false })
        {
            Tensor? pagedContext = DenseAsPagedAttention(be, cache, qRot, P, T, scale, out Tensor? handedBack);
            if (pagedContext is not null) return GateAndProject(be, pagedContext, gateRows, T, Hq * hd, sa);
            queries = handedBack!;
        }
        using Tensor? queriesBack = ReferenceEquals(queries, qRot) ? null : queries;

        using Tensor qT = new(new TensorShape(1, Hq, T, hd), DType.F32);
        be.Permute0213(qT, queries, T, Hq, hd);
        if (allVisible && (T <= DecodeAttentionRows || !HostSelection))
        {
            // Every key at or before each query is visible: the causal decode over the cache, which writes the token-major context. A
            // backend with no kernel for it (a head dim below its rows' range) takes the compact path below; the CPU runs it by reference.
            using Tensor ctx = new(new TensorShape(1, T, Hq * hd), DType.F32);
            AttentionCall decode = AttentionCall.FromDecodeWithLengths(ctx, qT, cache.Keys, cache.Values, [total], causal: true, scale);
            if (be.Device.IsCpu || be.PlanAttention(in decode).Row is not null)
            {
                using (StageProfiler.Begin(be, StageName, "attn.decode")) be.Attention(in decode);
                return GateAndProject(be, ctx.IntoShape(new TensorShape(T, Hq * hd)), gateRows, T, Hq * hd, sa);
            }
        }

        // The additive mask: query t (absolute P + t) sees the keys the selection keeps among 0..P+t, and no later key.
        float[] bias = new float[T * total];
        if (allVisible)
        {
            using StageProfiler.Scope maskScope = StageProfiler.Begin(be, StageName, "attn.mask");
            for (int t = 0; t < T; t++)
                for (int j = P + t + 1; j < total; j++) bias[t * total + j] = float.NegativeInfinity;
        }
        else
        {
            using StageProfiler.Scope indexerScope = StageProfiler.Begin(be, StageName, "attn.indexer");
            // The last use of h: reading it gives up its device copy.
            ReadOnlySpan<float> hHost = xT.AsReadOnlySpan<float>();
            bool[] visible = new bool[total];
            for (int t = 0; t < T; t++)
            {
                int[]? pos = positions is null ? null : [positions[t], positions[T + t], positions[2 * T + t]];
                cache.Indexer.Append(hHost.Slice(t * d, d), visible.AsSpan(0, P + t + 1), pos);
                for (int j = 0; j < total; j++) bias[t * total + j] = j <= P + t && visible[j] ? 0f : float.NegativeInfinity;
            }
        }
        Tensor ctxTok = new(new TensorShape(T, Hq * hd), DType.F32);
        Tensor kHead, vHead;
        using (StageProfiler.Begin(be, StageName, "attn.compact")) (kHead, vHead) = cache.Compact(be, total);
        using (kHead)
        using (vHead)
        using (Tensor maskT = HostMath.Tensor(bias, 1, 1, T, total))
        using (Tensor ctxHead = new(new TensorShape(1, Hq, T, hd), DType.F32))
        {
            using (StageProfiler.Begin(be, StageName, "attn.sdpa")) be.ScaledDotProductAttention(ctxHead, qT, kHead, vHead, maskT, scale);
            be.Permute0213(ctxTok, ctxHead, Hq, T, hd);
        }
        return GateAndProject(be, ctxTok, gateRows, T, Hq * hd, sa);
    }

    /// <summary>The context times <c>sigmoid(gate)</c>, then the output projection. Disposes <paramref name="context"/>.</summary>
    private Tensor GateAndProject(IBackend be, Tensor context, Tensor gateRows, int T, int width, string sa)
    {
        using Tensor ctx = context;
        using Tensor gateSig = new(new TensorShape(T, width), DType.F32);
        using Tensor gateFlat = gateRows.IntoShape(new TensorShape(T, width));
        be.Sigmoid(gateSig, gateFlat);
        using Tensor gated = new(new TensorShape(T, width), DType.F32);
        be.Mul(gated, ctx, gateSig);
        return Project(be, gated, T, _d, sa + "o_proj.weight");
    }

    /// <summary>Rows from which a pass whose keys are all visible attends through the selection's paged prefill kernel.</summary>
    private const int DensePagedMinRows = 64;

    /// <summary>The causal attention of <paramref name="T"/> rows that see every earlier key, as the selection's paged prefill kernel runs it
    /// (F.11: 16 rows at a time on F16 tensor cores) with each row's page line the identity over the groups it reaches, so it reads the same
    /// keys as the dense decode over the cache. The token-major context <c>[T, heads x head dim]</c>, or null when the backend would not take
    /// the call on that kernel (the dense decode then runs). Takes <paramref name="qRot"/> (<c>[1, T, heads, head dim]</c>); when it returns
    /// null, <paramref name="handedBack"/> holds the same queries in that shape.</summary>
    private Tensor? DenseAsPagedAttention(IBackend be, Qwen4AttentionCache cache, Tensor qRot, int P, int T, float scale, out Tensor? handedBack)
    {
        handedBack = null;
        int G = _cfg.IndexerCompressRatio, Hq = _cfg.NumHeads, hd = _cfg.HeadDim;
        DensePagedTable pass = DensePagedPass(be, P, T) ?? CreateDensePagedPass(be, P, T, G, (int)(cache.Keys.Shape[2] / G) - 1);
        TensorShape rotatedShape = qRot.Shape;
        Tensor context = new(new TensorShape(T, Hq * hd), DType.F32);
        Tensor q = qRot.IntoShape(new TensorShape(T, Hq, 1, hd));
        try
        {
            AttentionCall call = AttentionCall.FromPagedDecodeWithLengths(context, q, cache.Keys, cache.Values, pass.Pages, pass.Lengths,
                causal: true, scale);
            // The first attention layer of the pass asks the backend once whether its paged union row takes the call; the rest reuse that.
            // Every page a row reads (from its length) must lie whole in the buffer: the kernel's page union is sized by whole pages.
            pass.Admitted ??= (P + T + G - 1) / G <= cache.Keys.Shape[2] / G && be.PlanAttention(in call).Row?.Capability is
                { PagedKv: true, SequenceLengths: true, MaxQueryTokens: 1, UsesQueryKey: AttentionFormats.F16 };
            if (pass.Admitted != true)
            {
                context.Dispose();
                handedBack = q.IntoShape(rotatedShape);
                return null;
            }
            using (StageProfiler.Begin(be, StageName, "attn.dense_paged")) be.Attention(in call);
            Interlocked.Increment(ref _densePagedCalls);
            q.Dispose();
            return context;
        }
        catch
        {
            context.Dispose();
            q.Dispose();
            throw;
        }
    }

    /// <summary>One pass's identity page table on one backend (<see cref="DenseAsPagedAttention"/>), built by the pass's first attention layer
    /// and shared by the rest; whether the backend's paged union row takes it, once asked.</summary>
    private sealed class DensePagedTable(int start, int rows, Tensor table, AttentionKvPages pages, int[] lengths) : IDisposable
    {
        public int Start { get; } = start;
        public int Rows { get; } = rows;
        public AttentionKvPages Pages { get; } = pages;
        public int[] Lengths { get; } = lengths;
        public bool? Admitted { get; set; }
        public void Dispose() => table.Dispose();
    }

    private readonly Dictionary<IBackend, DensePagedTable> _densePaged = new(ReferenceEqualityComparer.Instance);
    private long _densePagedCalls;

    /// <summary>Attention layers that ran through <see cref="DenseAsPagedAttention"/> since the model was built; tests read it.</summary>
    internal long DensePagedCalls => Interlocked.Read(ref _densePagedCalls);

    /// <summary>The pass's table on <paramref name="be"/> when its first attention layer built it, else null.</summary>
    private DensePagedTable? DensePagedPass(IBackend be, int P, int T)
    {
        lock (_densePaged) return _densePaged.TryGetValue(be, out DensePagedTable? pass) && pass.Start == P && pass.Rows == T ? pass : null;
    }

    /// <summary>Builds the pass's identity page table on the host: row t reads groups 0..(P + t + 1) / G through itself, the rest -1.</summary>
    private DensePagedTable CreateDensePagedPass(IBackend be, int P, int T, int G, int highestPage)
    {
        int line = (P + T) / G + 1;
        Tensor table = new(new TensorShape(T, line), DType.I32);
        Span<int> pages = table.AsSpan<int>();
        int[] lengths = new int[T];
        for (int t = 0; t < T; t++)
        {
            int seen = P + t + 1, own = seen / G;
            lengths[t] = seen;
            Span<int> row = pages.Slice(t * line, line);
            for (int j = 0; j < line; j++) row[j] = j <= own ? j : -1;
        }
        DensePagedTable pass = new(P, T, table, new AttentionKvPages(table, G, highestPage) { DistinctPages = true }, lengths);
        lock (_densePaged)
        {
            if (_densePaged.Remove(be, out DensePagedTable? old)) old.Dispose();
            _densePaged[be] = pass;
        }
        return pass;
    }

    /// <summary>Frees the pass tables of <paramref name="only"/>, or of every backend.</summary>
    private void ReleaseDensePagedTables(IBackend? only)
    {
        lock (_densePaged)
        {
            foreach (IBackend be in _densePaged.Keys.ToArray())
            {
                if (only is not null && !ReferenceEquals(be, only)) continue;
                _densePaged[be].Dispose();
                _densePaged.Remove(be);
            }
        }
    }

    /// <summary>The <c>[1, T, head dim]</c> cos and sin tables of the rows <paramref name="P"/>..<paramref name="P"/>+<paramref name="T"/>-1 on
    /// <paramref name="be"/>: built on the host once per step and backend, then shared by that step's attention layers there. Freed by
    /// <see cref="ReleaseRopeTables"/> at the end of the step.</summary>
    private (Tensor Cos, Tensor Sin) RopeTables(IBackend be, int P, int T, int[]? positions)
    {
        lock (_stepRope)
        {
            foreach ((IBackend backend, Tensor cos, Tensor sin) in _stepRope)
                if (ReferenceEquals(backend, be)) return (cos, sin);
        }
        int hd = _cfg.HeadDim, R = _cfg.RotaryDim, half = R / 2;
        float[] invFreq = new float[half];
        for (int j = 0; j < half; j++) invFreq[j] = (float)(1.0 / Math.Pow(_cfg.RopeTheta, 2.0 * j / R));
        byte[] axes = Qwen4Rope.Axes(_cfg.MropeSection, half);
        float[] cosTable = new float[T * hd], sinTable = new float[T * hd];
        for (int t = 0; t < T; t++)
            for (int j = 0; j < half; j++)
            {
                float ang = (positions is null ? P + t : Qwen4Rope.Phase(positions, T, axes, t, j)) * invFreq[j];
                cosTable[t * hd + j] = cosTable[t * hd + j + half] = MathF.Cos(ang);
                sinTable[t * hd + j] = sinTable[t * hd + j + half] = MathF.Sin(ang);
            }
        // One upload each; the copies on the backend are what every layer of the step reads.
        Tensor cosT = new(new TensorShape(1, T, hd), DType.F32), sinT = new(new TensorShape(1, T, hd), DType.F32);
        using (Tensor cosHost = HostMath.Tensor(cosTable, 1, T, hd)) be.Scale(cosT, cosHost, 1f);
        using (Tensor sinHost = HostMath.Tensor(sinTable, 1, T, hd)) be.Scale(sinT, sinHost, 1f);
        lock (_stepRope) _stepRope.Add((be, cosT, sinT));
        return (cosT, sinT);
    }

    /// <summary>Frees the step's rotary tables: every backend's, or only <paramref name="only"/>'s (a pipelined pass releases its stage's
    /// while the other stage runs another pass).</summary>
    private void ReleaseRopeTables(IBackend? only = null)
    {
        ReleaseDensePagedTables(only);
        lock (_stepRope)
        {
            for (int i = _stepRope.Count - 1; i >= 0; i--)
            {
                (IBackend backend, Tensor cos, Tensor sin) = _stepRope[i];
                if (only is not null && !ReferenceEquals(backend, only)) continue;
                cos.Dispose();
                sin.Dispose();
                _stepRope.RemoveAt(i);
            }
        }
    }

    /// <summary>Gated DeltaNet over the <paramref name="T"/> new rows: projections, the causal conv and SiLU and the L2 norms (backend conv op),
    /// the delta-rule scan with the sigmoid output gate (backend op), then the output projection. The conv history and the recurrent state
    /// are the layer's carried tensors, advanced in place, so a call continues the sequence. Takes ownership of <paramref name="h"/>
    /// (<c>[T, d]</c>) and returns the output <c>[T, d]</c>; nothing is read on the host.</summary>
    private Tensor DeltaNetLayer(Tensor h, int T, int layer, Qwen4DecodeState st)
    {
        IBackend be = _layerBackends[layer];
        string la = Prefix + $"layers.{layer}.linear_attn.";
        int Hk = _cfg.LinearNumKeyHeads, Hv = _cfg.LinearNumValueHeads, dk = _cfg.LinearKeyHeadDim, dv = _cfg.LinearValueHeadDim;
        int keyDim = Hk * dk, valueDim = Hv * dv, convDim = ConvDim(), K = _cfg.LinearConvKernel, d = _d;
        Tensor history = st.Layers[layer].ConvHistory!, state = st.Layers[layer].Recurrent!;

        using Tensor xT = h;
        StageProfiler.Scope proj = StageProfiler.Begin(be, StageName, "dn.proj");
        using Tensor qkRaw = new(new TensorShape(T, 2 * keyDim), DType.F32);
        using Tensor vRaw = new(new TensorShape(T, valueDim), DType.F32);
        using Tensor zT = new(new TensorShape(T, valueDim), DType.F32);
        be.LinearMulti(xT, [new LinearOp(qkRaw, _m[la + "in_proj_qk.weight"], null), new LinearOp(vRaw, _m[la + "in_proj_v.weight"], null),
            new LinearOp(zT, _m[la + "in_proj_z.weight"], null)]);
        using Tensor alphaT = Project(be, xT, T, Hv, la + "in_proj_a.weight");
        using Tensor betaT = Project(be, xT, T, Hv, la + "in_proj_b.weight");
        proj.Dispose();
        if (T == 1)
        {
            // A decode step: the conv, norms, gates, state update and gated norm as one op, the bits of the ops below.
            using Tensor stepOut = new(new TensorShape(1, valueDim), DType.F32);
            using StageProfiler.Scope stepScope = StageProfiler.Begin(be, StageName, "delta.step_and_out");
            be.SsmGatedDeltaStep(stepOut, state, history, qkRaw, vRaw, zT, alphaT, betaT, _tensors[la + "conv1d.weight"], _tensors[la + "dt_bias"],
                _tensors[la + "neg_exp_A"], _tensors[la + "norm.weight"], K, Hk, dk, Hv, dv, 1e-6f, 1f / MathF.Sqrt(dk), _cfg.RmsNormEps,
                sigmoidGate: !_cfg.OutputGateSilu);
            return OutProjection(be, stepOut, 1, d, la + "out_proj.weight");
        }
        using Tensor mixedT = new(new TensorShape(T, convDim), DType.F32);
        using Tensor qT = new(new TensorShape(T, keyDim), DType.F32);
        using Tensor kT = new(new TensorShape(T, keyDim), DType.F32);
        using Tensor vT = new(new TensorShape(T, valueDim), DType.F32);
        using (StageProfiler.Begin(be, StageName, "dn.conv"))
        {
            be.Concat(mixedT, [qkRaw, vRaw], 1);
            be.SsmConvSplitPrefill(qT, kT, vT, mixedT, history, _tensors[la + "conv1d.weight"], K, Hk, dk, Hv, dv, 1e-6f,
                1f / MathF.Sqrt(dk));
        }

        using Tensor outT = new(new TensorShape(T, valueDim), DType.F32);
        StageProfiler.Scope scan = StageProfiler.Begin(be, StageName, "dn.scan");
        if (_cfg.OutputGateSilu)
        {
            be.SsmDeltaPrefill(outT, state, qT, kT, vT, zT, alphaT, betaT, _tensors[la + "dt_bias"], _tensors[la + "neg_exp_A"],
                _tensors[la + "norm.weight"], Hv, dv, dk, Hv / Hk, _cfg.RmsNormEps);
        }
        else
        {
            be.SsmDeltaPrefillSigmoidGate(outT, state, qT, kT, vT, zT, alphaT, betaT, _tensors[la + "dt_bias"],
                _tensors[la + "neg_exp_A"], _tensors[la + "norm.weight"], Hv, dv, dk, Hv / Hk, _cfg.RmsNormEps);
        }
        scan.Dispose();
        using StageProfiler.Scope outScope = StageProfiler.Begin(be, StageName, "dn.out");
        return OutProjection(be, outT, T, d, la + "out_proj.weight");
    }

    /// <summary>The Gated DeltaNet output projection: a Q8_0 one (numerics.qwen4SsmOutQ8) reads its F32 input as it is
    /// (<see cref="IBackend.LinearF32Input(Tensor, Tensor, Tensor)"/>), as the F16 projection it replaces does.</summary>
    private Tensor OutProjection(IBackend be, Tensor x, int rows, int outDim, string key)
    {
        Tensor w = _m[key];
        if (w.DType != DType.Q8_0) return Project(be, x, rows, outDim, key);
        Tensor y = new(new TensorShape(rows, outDim), DType.F32);
        be.LinearF32Input(y, x, w);
        return y;
    }

    /// <summary>A projection <c>y = x Wᵀ</c> on <paramref name="be"/> from a tensor to a new tensor <c>[rows, outDim]</c>; no host copy.</summary>
    private Tensor Project(IBackend be, Tensor x, int rows, int outDim, string key)
    {
        Tensor y = new(new TensorShape(rows, outDim), DType.F32);
        be.Linear(y, x, _m[key], null);
        return y;
    }

    /// <summary>Sparse MoE through the layer's <see cref="MoeFeedForward"/>: softmax router with top-k and renormalized weights, gated
    /// SwiGLU experts, and the shared expert scaled by its sigmoid gate. When a <see cref="MoeExpertOffload"/> is attached to the layer
    /// the routed experts it does not hold run on the host or stream to the device; otherwise they run resident. Takes ownership of
    /// <paramref name="h"/> (<c>[T, d]</c>) and returns the output <c>[T, d]</c>.</summary>
    private Tensor MoeLayer(Tensor h, int T, int layer)
    {
        using Tensor x = h.IntoShape(new TensorShape(1, T, _d));
        return _moe[layer]!.Forward(_layerBackends[layer], x, T).IntoShape(new TensorShape(T, _d));
    }
}
