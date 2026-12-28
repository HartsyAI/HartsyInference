using HartsyInference.Core.Backends;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Mhc;

namespace HartsyInference.LLM.Ssm;

public sealed unsafe partial class Qwen35Model
{
    /// <summary>The two F32 routers of one physical layer's hyper-connections (<c>mhc_attn</c> and <c>mhc_ffn</c>): a <c>[2 * streams + streams^2, streams * dim]</c> projection and its bias each.</summary>
    internal sealed record MhcRouterWeights(float[] AttnProjection, float[] AttnBias, float[] FfnProjection, float[] FfnBias);

    /// <summary>One router as tensors the backend multiplies with: the projection <c>[mix, streams * dim]</c> and the bias <c>[mix]</c>, F32.</summary>
    private sealed record MhcRouterTensors(Tensor Projection, Tensor Bias);

    private RopeScaling _ropeScaling = RopeScaling.None;
    private SenseNovaLoopConfig? _loop;
    private readonly Dictionary<int, (MhcRouterTensors Attn, MhcRouterTensors Ffn)> _mhcRouters = [];
    private readonly List<Tensor> _mhcDeviceTensors = [];
    private Tensor? _mhcNormWeight, _mhcUnitScale, _mhcMeanWeights;

    /// <summary>What a captured decode step hands the attention sublayers: the rope tables and the device position (null for the eager path).</summary>
    private sealed record GraphStepContext(Tensor Cos, Tensor Sin, ulong DevicePos);

    /// <summary>The RoPE frequency scaling the full-attention layers apply (YaRN on SenseNova-Loop; none otherwise).</summary>
    public RopeScaling RopeScaling => _ropeScaling;

    /// <summary>The Loop execution plan when this model is a SenseNova-Loop checkpoint; null for a plain Qwen3.5.</summary>
    /// <remarks>Layers of the model are then execution slots: <see cref="NumLayers"/> is the slot count, state and caches are per slot, and
    /// the weights of a repeated physical layer are the same tensors under every slot that runs it.</remarks>
    public SenseNovaLoopConfig? LoopPlan => _loop;

    /// <summary>Installs the Loop plan, its routers and the RoPE scaling a loader read from the checkpoint.</summary>
    internal void ConfigureLoop(SenseNovaLoopConfig loop, IReadOnlyDictionary<int, MhcRouterWeights> routers, RopeScaling ropeScaling)
    {
        ArgumentNullException.ThrowIfNull(loop);
        ArgumentNullException.ThrowIfNull(routers);
        if (loop.Slots != NumLayers)
        {
            throw new ArgumentException($"The Loop plan has {loop.Slots} slots; the model has {NumLayers} layers.", nameof(loop));
        }
        for (int p = loop.MhcStart; p < loop.MhcEnd; p++)
        {
            if (!routers.ContainsKey(p)) throw new ArgumentException($"No mHC routers for physical layer {p}.", nameof(routers));
        }
        _loop = loop;
        _ropeScaling = ropeScaling;

        // The routers run on the backend like every other op: their tensors join the weights the device keeps resident, and the streams never leave it
        // between layers (the host path read and wrote them twice per layer, with a sync each time).
        int hc = loop.Streams, flat = hc * DModel, mix = (2 + hc) * hc;
        _mhcNormWeight = Constant(flat, 1f);
        _mhcUnitScale = Constant(3, 1f);
        _mhcMeanWeights = Constant(hc, 1f / hc);   // the leave-the-range average of one token, resident so a captured step reads it without an upload
        for (int p = loop.MhcStart; p < loop.MhcEnd; p++)
        {
            MhcRouterWeights w = routers[p];
            _mhcRouters[p] = (Router(w.AttnProjection, w.AttnBias, mix, flat), Router(w.FfnProjection, w.FfnBias, mix, flat));
        }
    }

    /// <summary>Sets the RoPE scaling of a model built without a Loop plan.</summary>
    internal void ConfigureRope(RopeScaling ropeScaling) => _ropeScaling = ropeScaling;

    private Tensor Constant(int count, float value)
    {
        Tensor t = new(new TensorShape(count), DType.F32);
        _mhcDeviceTensors.Add(t);
        t.AsSpan<float>().Fill(value);
        return t;
    }

    private MhcRouterTensors Router(float[] projection, float[] bias, int mix, int flat)
    {
        if (projection.LongLength != (long)mix * flat || bias.Length != mix)
            throw new InvalidDataException($"Expected an mHC projection [{mix}, {flat}] and bias [{mix}].");
        Tensor w = new(new TensorShape(mix, flat), DType.F32);
        _mhcDeviceTensors.Add(w);
        projection.AsSpan().CopyTo(w.AsSpan<float>());
        Tensor b = new(new TensorShape(mix), DType.F32);
        _mhcDeviceTensors.Add(b);
        bias.AsSpan().CopyTo(b.AsSpan<float>());
        return new MhcRouterTensors(w, b);
    }

    /// <summary>Derives one router's pre, post and comb coefficients from the streams: the flattened stream normalized by its RMS (epsilon inside the
    /// square root), projected to the mixes, then split and Sinkhorn-normalized (<c>MHCRouter.forward</c>). <c>comb</c> comes back transposed, the layout
    /// <see cref="IBackend.HcPostMix"/> takes, because the checkpoint mixes with <c>matmul(mix, residual)</c>.</summary>
    private (Tensor Pre, Tensor Post, Tensor Comb) Route(IBackend backend, ref Tensor streams, MhcRouterTensors router, int seq)
    {
        SenseNovaLoopConfig loop = _loop!;
        HyperConnectionConfig config = loop.HyperConnection(DModel, Eps);
        int hc = loop.Streams, flat = hc * DModel, mix = (2 + hc) * hc;
        // The flattened view hands the streams' storage over (no copy, no transfer) and gives it back below: a plain view would have to read the device copy back.
        using Tensor normalized = new(new TensorShape(1, seq, flat), DType.F32);
        Tensor flatStreams = streams.IntoShape(new TensorShape(1, seq, flat));
        backend.RmsNorm(normalized, flatStreams, _mhcNormWeight!, config.NormEps);
        streams = flatStreams.IntoShape(new TensorShape(seq, hc, DModel));
        using Tensor mixes = new(new TensorShape(1, seq, mix), DType.F32);
        backend.Linear(mixes, normalized, router.Projection, null);
        Tensor pre = new(new TensorShape(seq, hc), DType.F32);
        Tensor post = new(new TensorShape(seq, hc), DType.F32);
        using Tensor comb = new(new TensorShape(seq, hc, hc), DType.F32);
        backend.HcSplitSinkhorn(pre, post, comb, mixes, _mhcUnitScale!, router.Bias, hc, config.SinkhornIters, config.SinkhornEps, config.PreEps, config.PostMultiplier);
        Tensor transposed = new(new TensorShape(seq, hc, hc), DType.F32);
        backend.Transpose2D(transposed, comb, hc, hc);
        return (pre, post, transposed);
    }

    /// <summary>The sublayer input: the streams weighted by <c>pre</c> and summed (<c>[1, seq, DModel]</c>, caller owns).</summary>
    private Tensor Collapse(IBackend backend, Tensor streams, Tensor pre, int seq)
    {
        Tensor y = new(new TensorShape(1, seq, DModel), DType.F32);
        backend.HcPreMix(y, streams, pre);
        if (_loop!.PreScale != 1f) backend.Scale(y, y, _loop.PreScale);
        return y;
    }

    /// <summary>The streams after a sublayer: the old streams mixed by <c>comb</c> plus the sublayer output <paramref name="branch"/> through <c>post</c> (caller owns).</summary>
    private Tensor Expand(IBackend backend, Tensor branch, Tensor streams, Tensor post, Tensor comb, int seq)
    {
        Tensor next = new(new TensorShape(seq, _loop!.Streams, DModel), DType.F32);
        backend.HcPostMix(next, branch, streams, post, comb);
        return next;
    }

    /// <summary>One decoder layer of a Loop checkpoint's hyper-connection range: two residual streams, a router before each sublayer that
    /// collapses them into the sublayer input and then mixes and writes the output back (<c>MHCDecoderLayer.forward</c>). Everything runs on the backend and the
    /// streams stay on it between layers.</summary>
    /// <param name="h">The hidden state entering the range; read only at the first layer of the range.</param>
    /// <param name="streams">The streams <c>[seq, streams, DModel]</c>, created at the first layer and carried between layers (this method replaces and disposes them).</param>
    /// <returns>At the last layer of the range the streams averaged back into a hidden state (caller owns); null elsewhere.</returns>
    private Tensor? MhcBlock(IBackend backend, Tensor h, ref Tensor? streams, int i, int seq, Tensor? ropeCos, Tensor? ropeSin, GraphStepContext? graph = null)
    {
        SenseNovaLoopConfig loop = _loop!;
        int hc = loop.Streams, d = DModel, physical = loop.Plan[i];
        string p = $"blk.{i}";
        if (loop.EntersStreams(i))
        {
            streams?.Dispose();
            streams = new Tensor(new TensorShape(seq, hc, d), DType.F32);
            // h is [1, seq, d]; for the one token of a decode step that is already [seq, 1, d], so no copy (a captured step cannot read a tensor back to reshape it).
            Tensor copy = h;
            if (seq != 1)
            {
                copy = new Tensor(new TensorShape(seq, 1, d), DType.F32);
                backend.CopyTo(copy, h);
            }
            Tensor[] copies = new Tensor[hc];
            Array.Fill(copies, copy);
            backend.Concat(streams, copies, 1);
            if (seq != 1) copy.Dispose();
        }
        else if (streams is null)
        {
            throw new InvalidOperationException($"Slot {i} (layer {physical}) is inside the hyper-connection range but no layer entered it.");
        }
        (MhcRouterTensors attnRouter, MhcRouterTensors ffnRouter) = _mhcRouters[physical];

        // Attention half: collapse, norm (inside the core), attention, mix and write back.
        (Tensor pre, Tensor post, Tensor comb) = Route(backend, ref streams, attnRouter, seq);
        using (pre) using (post) using (comb)
        {
            using Tensor branchIn = Collapse(backend, streams, pre, seq);
            using Tensor branch = graph is not null
                ? (_isLinear[i] ? LinearDeviceCore(backend, branchIn, i) : AttnGraphCore(backend, branchIn, i, graph.Cos, graph.Sin, graph.DevicePos))
                : (_isLinear[i] ? LinearAttnCore(backend, branchIn, i, seq) : FullAttnCore(backend, branchIn, i, seq, ropeCos, ropeSin));
            Tensor expanded = Expand(backend, branch, streams, post, comb, seq);
            streams.Dispose();
            streams = expanded;
        }

        // Feed-forward half.
        (pre, post, comb) = Route(backend, ref streams, ffnRouter, seq);
        using (pre) using (post) using (comb)
        {
            using Tensor collapsed = Collapse(backend, streams, pre, seq);
            using Tensor preFfn = new(new TensorShape(1, seq, d), DType.F32);
            backend.RmsNorm(preFfn, collapsed, W($"{p}.post_attention_norm.weight"), Eps);
            using Tensor branch = Ffn(backend, preFfn, p, i, seq);
            Tensor expanded = Expand(backend, branch, streams, post, comb, seq);
            streams.Dispose();
            streams = expanded;
        }

        if (!loop.LeavesStreams(i)) return null;
        // The streams averaged back into one hidden state: the same collapse with every weight 1 / streams.
        Tensor left = new(new TensorShape(1, seq, d), DType.F32);
        if (seq == 1)
        {
            backend.HcPreMix(left, streams, _mhcMeanWeights!);
        }
        else
        {
            using Tensor mean = new(new TensorShape(seq, hc), DType.F32);
            backend.Fill(mean, 1f / hc);
            backend.HcPreMix(left, streams, mean);
        }
        streams.Dispose();
        streams = null;
        return left;
    }
}
