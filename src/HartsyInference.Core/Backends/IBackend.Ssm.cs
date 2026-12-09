using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

// Gated-DeltaNet (Qwen3.5) prefill over a whole token sequence; the host reference is the default.
public partial interface IBackend
{
    /// <summary>Gated-DeltaNet prefill, part 1, over <c>seq</c> tokens: the causal depthwise conv over
    /// <c>[history ; qkvMixed]</c> plus SiLU, the <c>[q | k | v]</c> split, and the per-head L2 norm of q (then scaled by
    /// <paramref name="qScale"/>) and k. <paramref name="history"/> (<c>[kernel−1, convDim]</c>, the previous call's last
    /// pre-conv rows) is advanced to this call's last rows, so prefill can run in chunks.</summary>
    /// <param name="q">F32 <c>[seq, kHeads·skDim]</c>.</param>
    /// <param name="k">F32 <c>[seq, kHeads·skDim]</c>.</param>
    /// <param name="v">F32 <c>[seq, vHeads·svDim]</c>.</param>
    /// <param name="qkvMixed">F32 <c>[seq, convDim]</c> fused projection, <c>convDim = 2·kHeads·skDim + vHeads·svDim</c>.</param>
    /// <param name="history">F32 <c>[kernel−1, convDim]</c> conv carry, updated in place.</param>
    /// <param name="convW">F32 <c>[convDim, kernel]</c> depthwise taps.</param>
    void SsmConvSplitPrefill(Tensor q, Tensor k, Tensor v, Tensor qkvMixed, Tensor history, Tensor convW,
        int kernel, int kHeads, int skDim, int vHeads, int svDim, float eps, float qScale) =>
        GatedDeltaNetReference.ConvSplit(q, k, v, qkvMixed, history, convW, kernel, kHeads, skDim, vHeads, svDim, eps, qScale);

    /// <summary>Gated-DeltaNet prefill, part 2: the delta-rule recurrence over every token in order, carrying
    /// <paramref name="state"/>, then the gated RMSNorm <c>rmsnorm(o)·normW·silu(z)</c> per head. Per token and value
    /// head: <c>S ·= exp(softplus(alpha + dtBias)·ssmA)</c>, <c>S += k ⊗ ((v − S·k)·sigmoid(betaRaw))</c>, <c>o = S·q</c>.</summary>
    /// <param name="output">F32 <c>[seq, hv·sv]</c>.</param>
    /// <param name="state">F32 <c>[hv, sv, sk]</c> recurrent state, updated in place.</param>
    /// <param name="q">F32 <c>[seq, kHeads·sk]</c> from <see cref="SsmConvSplitPrefill"/>.</param>
    /// <param name="k">F32 <c>[seq, kHeads·sk]</c> from <see cref="SsmConvSplitPrefill"/>.</param>
    /// <param name="v">F32 <c>[seq, hv·sv]</c>.</param>
    /// <param name="z">F32 <c>[seq, hv·sv]</c> output-gate projection (pre-SiLU).</param>
    /// <param name="alphaRaw">F32 <c>[seq, hv]</c> decay projection.</param>
    /// <param name="betaRaw">F32 <c>[seq, hv]</c> write-strength projection (pre-sigmoid).</param>
    /// <param name="repeat">Value heads per key head (key head = value head / repeat).</param>
    void SsmDeltaPrefill(Tensor output, Tensor state, Tensor q, Tensor k, Tensor v, Tensor z, Tensor alphaRaw,
        Tensor betaRaw, Tensor dtBias, Tensor ssmA, Tensor normW, int hv, int sv, int sk, int repeat, float eps) =>
        GatedDeltaNetReference.DeltaScan(output, state, q, k, v, z, alphaRaw, betaRaw, dtBias, ssmA, normW, hv, sv, sk, repeat, eps);

    /// <summary>The Qwen4 delta-rule prefill: <see cref="SsmDeltaPrefill"/> with the output gate <c>rmsnorm(o)·normW·sigmoid(z)</c>.
    /// The default refuses rather than falling back to the host: the gate is a Qwen4 kernel path, and a silent SiLU fallback would be wrong.
    /// Kept as a separate op until the GPU phase, when it folds into <see cref="SsmDeltaPrefill"/> behind a gate argument.</summary>
    void SsmDeltaPrefillSigmoidGate(Tensor output, Tensor state, Tensor q, Tensor k, Tensor v, Tensor z, Tensor alphaRaw,
        Tensor betaRaw, Tensor dtBias, Tensor ssmA, Tensor normW, int hv, int sv, int sk, int repeat, float eps) =>
        throw NotSupportedPrimitive(nameof(SsmDeltaPrefillSigmoidGate));

    /// <summary>The Gated DeltaNet step of one token from its fused input projection: <paramref name="projection"/> is <c>[1, P]</c> F32 with
    /// the columns <c>[q k | v | z | beta | alpha]</c> (<c>P = 2·kHeads·sk + 2·hv·sv + 2·hv</c>). The step is <see cref="SsmConvSplitPrefill"/>
    /// over the <c>[q k | v]</c> columns (L2 norm eps <paramref name="l2Eps"/>, q scale <paramref name="qScale"/>), then
    /// <see cref="SsmDeltaPrefill"/> (or <see cref="SsmDeltaPrefillSigmoidGate"/> with <paramref name="sigmoidGate"/>) with z, alpha and beta
    /// cut from the same row; <paramref name="history"/> and <paramref name="state"/> advance in place. The default composes those ops.</summary>
    /// <param name="output">F32 <c>[1, hv·sv]</c>.</param>
    void SsmGatedDeltaDecode(Tensor output, Tensor state, Tensor history, Tensor projection, Tensor convW, Tensor dtBias, Tensor ssmA,
        Tensor normW, int kernel, int kHeads, int sk, int hv, int sv, float l2Eps, float qScale, float normEps, bool sigmoidGate)
        => ComposeSsmGatedDeltaDecode(this, output, state, history, projection, convW, dtBias, ssmA, normW, kernel, kHeads, sk, hv, sv,
            l2Eps, qScale, normEps, sigmoidGate);

    /// <summary>The unfused form of <see cref="SsmGatedDeltaDecode"/>: column slices, the conv and split, the delta scan.</summary>
    static void ComposeSsmGatedDeltaDecode(IBackend b, Tensor output, Tensor state, Tensor history, Tensor projection, Tensor convW,
        Tensor dtBias, Tensor ssmA, Tensor normW, int kernel, int kHeads, int sk, int hv, int sv, float l2Eps, float qScale, float normEps,
        bool sigmoidGate)
    {
        int keyDim = kHeads * sk, valueDim = hv * sv, convDim = 2 * keyDim + valueDim;
        if (projection.ElementCount != convDim + valueDim + 2L * hv)
            throw new ArgumentException($"The projection must hold one row of {convDim + valueDim + 2 * hv} values.", nameof(projection));
        using Tensor mixed = new(new TensorShape(1, convDim), DType.F32);
        using Tensor z = new(new TensorShape(1, valueDim), DType.F32);
        using Tensor beta = new(new TensorShape(1, hv), DType.F32);
        using Tensor alpha = new(new TensorShape(1, hv), DType.F32);
        b.SliceLastDim(mixed, projection, 0);
        b.SliceLastDim(z, projection, convDim);
        b.SliceLastDim(beta, projection, convDim + valueDim);
        b.SliceLastDim(alpha, projection, convDim + valueDim + hv);
        using Tensor q = new(new TensorShape(1, keyDim), DType.F32);
        using Tensor k = new(new TensorShape(1, keyDim), DType.F32);
        using Tensor v = new(new TensorShape(1, valueDim), DType.F32);
        b.SsmConvSplitPrefill(q, k, v, mixed, history, convW, kernel, kHeads, sk, hv, sv, l2Eps, qScale);
        if (sigmoidGate) b.SsmDeltaPrefillSigmoidGate(output, state, q, k, v, z, alpha, beta, dtBias, ssmA, normW, hv, sv, sk, hv / kHeads, normEps);
        else b.SsmDeltaPrefill(output, state, q, k, v, z, alpha, beta, dtBias, ssmA, normW, hv, sv, sk, hv / kHeads, normEps);
    }

    /// <summary>Delta-rule prefill with a per-key-channel decay (Kimi KDA), over <c>seq</c> tokens. Per token and value head:
    /// <c>S[:, c] ·= exp(logDecay[c])</c>, <c>S += k ⊗ ((v − S·k)·sigmoid(betaRaw))</c>, <c>o = S·q</c>. The output is the raw
    /// recurrence; the caller applies the gated norm. The gate formula stays with the model, so this op serves any family that
    /// decays per key channel.</summary>
    /// <param name="output">F32 <c>[seq, hv·sv]</c>.</param>
    /// <param name="state">F32 <c>[hv, sv, sk]</c> recurrent state, updated in place.</param>
    /// <param name="q">F32 <c>[seq, (hv/repeat)·sk]</c>, already scaled.</param>
    /// <param name="k">F32 <c>[seq, (hv/repeat)·sk]</c>, already L2-normalized.</param>
    /// <param name="v">F32 <c>[seq, hv·sv]</c>.</param>
    /// <param name="logDecay">F32 <c>[seq, hv·sk]</c> log-decay per key channel, at most zero.</param>
    /// <param name="betaRaw">F32 <c>[seq, hv]</c> write-strength projection (pre-sigmoid).</param>
    /// <param name="repeat">Value heads per key head (key head = value head / repeat).</param>
    void SsmChannelDecayPrefill(Tensor output, Tensor state, Tensor q, Tensor k, Tensor v, Tensor logDecay, Tensor betaRaw,
        int hv, int sv, int sk, int repeat) =>
        GatedDeltaNetReference.ChannelDecayScan(output, state, q, k, v, logDecay, betaRaw, hv, sv, sk, repeat);

    /// <summary>Qwen3.5 SSM decode step (seq=1), part 1: causal depthwise conv step + SiLU + q/k/v split + per-head L2 norms.</summary>
    /// <remarks><paramref name="history"/> is the device-persistent conv ring, shifted in place. CUDA-only (graph-capable backends).</remarks>
    void SsmConvSplitStep(Tensor q, Tensor k, Tensor v, Tensor qkvMixed, Tensor history, Tensor convW,
        int kernel, int kHeads, int skDim, int vHeads, int svDim, float eps, float qScale)
        => throw new NotSupportedException("SsmConvSplitStep requires a CUDA backend.");

    /// <summary>Qwen3.5 SSM decode step (seq=1), part 2: delta-rule recurrence + gated RMSNorm.</summary>
    /// <remarks><paramref name="state"/> is the device-persistent [hv, sv, sk] recurrent state. CUDA-only.</remarks>
    void SsmDeltaStep(Tensor output, Tensor state, Tensor q, Tensor k, Tensor v, Tensor z, Tensor alphaRaw,
        Tensor betaRaw, Tensor dtBias, Tensor ssmA, Tensor normW, int hv, int sv, int sk, int repeat, float eps)
        => throw new NotSupportedException("SsmDeltaStep requires a CUDA backend.");
}
