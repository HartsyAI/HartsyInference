using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>Single T5 encoder block: RMSNorm → SelfAttention → Residual → RMSNorm → GEGLU FFN → Residual. All linear layers are bias-free (T5 v1.1 convention).</summary>
public sealed unsafe class T5Block
{
    private readonly int _dModel;
    private readonly int _numHeads;
    private readonly int _headDim;
    private readonly float _eps;
    private readonly float _attnScale;
    private readonly AttentionLayer _attention;
    // FFN flavor: v1.1/UMT5 use a gated FFN (wi_0/wi_1, GELU gate); v1.0 (google/t5-base, MusicGen) uses a
    // single wi projection with a ReLU activation. Both share the wo output projection and the layer_norm.
    private readonly bool _gatedFeedForward;
    private readonly bool _useReluActivation;

    // Self-attention sublayer
    private Tensor? _attnNormWeight;
    private Tensor? _qWeight;
    private Tensor? _kWeight;
    private Tensor? _vWeight;
    private Tensor? _oWeight;

    // FFN sublayer. v1.1/UMT5 gated: wi_0 (gate, GELU) + wi_1 (linear); v1.0 non-gated: single wi (ReLU).
    private Tensor? _ffnNormWeight;
    private Tensor? _wi0Weight;  // gate projection (goes through GeLU) — gated mode only
    private Tensor? _wi1Weight;  // linear projection — gated mode only
    private Tensor? _wiWeight;   // single projection — non-gated (v1.0) mode only
    private Tensor? _woWeight;   // output projection

    public T5Block(int dModel, int numHeads, int headDim, float eps, bool gatedFeedForward = true, bool useReluActivation = false, float attentionScale = 1f)
    {
        _dModel = dModel;
        _numHeads = numHeads;
        _headDim = headDim;
        _eps = eps;
        _gatedFeedForward = gatedFeedForward;
        _useReluActivation = useReluActivation;
        _attnScale = attentionScale;
        _attention = new(new AttentionLayerConfig { Heads = numHeads, KvHeads = numHeads, HeadDim = headDim, Scale = _attnScale });
    }

    /// <summary>Loads weights for this block from named tensors using T5 HuggingFace naming.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix) =>
        LoadWeights(weights, prefix, null);

    internal void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix, ICollection<IDisposable>? owned)
    {
        Tensor Norm(Tensor source) => owned is null ? TensorCasts.EnsureF32(source) : TensorCasts.EnsureF32(source, owned);

        // Attention sublayer (layer.0)
        // Norm weights must be F32 — they go through backend.RmsNorm with F32 input
        _attnNormWeight = Norm(weights[$"{prefix}.layer.0.layer_norm.weight"]);
        _qWeight = weights[$"{prefix}.layer.0.SelfAttention.q.weight"];
        _kWeight = weights[$"{prefix}.layer.0.SelfAttention.k.weight"];
        _vWeight = weights[$"{prefix}.layer.0.SelfAttention.v.weight"];
        _oWeight = weights[$"{prefix}.layer.0.SelfAttention.o.weight"];

        // FFN sublayer (layer.1) — named DenseReluDense regardless of flavor. v1.1/UMT5 store a gated pair
        // (wi_0 + wi_1); the original v1.0 (google/t5-base, MusicGen) stores a single wi with ReLU.
        _ffnNormWeight = Norm(weights[$"{prefix}.layer.1.layer_norm.weight"]);
        if (_gatedFeedForward)
        {
            _wi0Weight = weights[$"{prefix}.layer.1.DenseReluDense.wi_0.weight"];
            _wi1Weight = weights[$"{prefix}.layer.1.DenseReluDense.wi_1.weight"];
        }
        else
        {
            _wiWeight = weights[$"{prefix}.layer.1.DenseReluDense.wi.weight"];
        }
        _woWeight = weights[$"{prefix}.layer.1.DenseReluDense.wo.weight"];
    }

    /// <summary>Enumerates all weight tensors for GPU preloading.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        if (_attnNormWeight is not null) yield return _attnNormWeight;
        if (_qWeight is not null) yield return _qWeight;
        if (_kWeight is not null) yield return _kWeight;
        if (_vWeight is not null) yield return _vWeight;
        if (_oWeight is not null) yield return _oWeight;
        if (_ffnNormWeight is not null) yield return _ffnNormWeight;
        if (_wi0Weight is not null) yield return _wi0Weight;
        if (_wi1Weight is not null) yield return _wi1Weight;
        if (_wiWeight is not null) yield return _wiWeight;
        if (_woWeight is not null) yield return _woWeight;
    }

    /// <summary>Forward pass: input [B, seqLen, dModel] + positionBias [1, numHeads, seqLen, seqLen] + optional attentionMask → output [B, seqLen, dModel].</summary>
    public unsafe Tensor Forward(IBackend backend, Tensor input, Tensor positionBias, Tensor? attentionMask, float qTau = 1f)
    {
        using TensorScratch scratch = new(6);
        return scratch.Detach(ForwardTracked(scratch, backend, input, positionBias, attentionMask, qTau));
    }

    /// <summary>Runs one block with borrowed inputs and leaves the output in the encoder's scratch scope.</summary>
    internal Tensor ForwardTracked(TensorScratch scratch, IBackend backend, Tensor input, Tensor positionBias,
        Tensor? attentionMask, float qTau)
    {
        int batch = (int)input.Shape[0];
        int seqLen = (int)input.Shape[1];
        TensorShape hidShape = new TensorShape(batch, seqLen, _dModel);
        // The attention width is heads × d_kv, which differs from d_model in T5-11B.
        TensorShape innerShape = new TensorShape(batch, seqLen, _numHeads * _headDim);

        // --- Self-Attention sublayer ---

        Tensor normed = scratch.New(hidShape);
        backend.RmsNorm(normed, input, _attnNormWeight!, _eps);

        // Q, K, V projections (no bias) — weight shape: [heads·d_kv, dModel]
        Tensor query = scratch.New(innerShape);
        backend.Linear(query, normed, _qWeight!, null);
        if (qTau != 1f)
        {
            // ERG weakened pass (upstream SelfAttention.q forward hook, τ=0.01).
            float* qp = (float*)query.DataPointer;
            long qn = query.Shape.ElementCount;
            for (long qi = 0; qi < qn; qi++) qp[qi] *= qTau;
        }
        Tensor key = scratch.New(innerShape);
        backend.Linear(key, normed, _kWeight!, null);
        Tensor value = scratch.New(innerShape);
        backend.Linear(value, normed, _vWeight!, null);
        scratch.Release(normed);

        // Reshape to multi-head: [B, seqLen, heads·d_kv] → [B, numHeads, seqLen, headDim]
        TensorShape mhShape = new TensorShape(batch, _numHeads, seqLen, _headDim);
        Tensor queryMh = scratch.New(mhShape);
        Tensor keyMh = scratch.New(mhShape);
        Tensor valueMh = scratch.New(mhShape);

        DiTUtils.ReshapeToMultiHead(queryMh, query, batch, seqLen, _numHeads, _headDim);
        DiTUtils.ReshapeToMultiHead(keyMh, key, batch, seqLen, _numHeads, _headDim);
        DiTUtils.ReshapeToMultiHead(valueMh, value, batch, seqLen, _numHeads, _headDim);
        scratch.Release(query);
        scratch.Release(key);
        scratch.Release(value);

        // Attention: scores = Q @ K^T · scale + positionBias [+ attentionMask]
        // Build combined mask: positionBias + attentionMask
        Tensor combinedMask = BuildAttentionMask(scratch, positionBias, attentionMask, batch, seqLen);

        // T5 does not divide QK by sqrt(d_kv); the relative position bias carries the scale.
        Tensor attnOut = scratch.New(mhShape);
        _attention.AttendHeadMajorOperands(backend, queryMh, keyMh, valueMh, new AttentionCallContext { Bias = combinedMask },
            OperandOwnership.None, attnOut);
        scratch.Release(queryMh);
        scratch.Release(keyMh);
        scratch.Release(valueMh);
        // The unmasked single-item case borrows the encoder's cached position bias.
        if (!ReferenceEquals(combinedMask, positionBias)) scratch.Release(combinedMask);

        // Reshape back: [B, numHeads, seqLen, headDim] → [B, seqLen, heads·d_kv]
        Tensor merged = scratch.New(innerShape);
        DiTUtils.ReshapeFromMultiHead(merged, attnOut, batch, seqLen, _numHeads, _headDim);
        scratch.Release(attnOut);

        Tensor attnProjected = scratch.New(hidShape);
        backend.Linear(attnProjected, merged, _oWeight!, null);
        scratch.Release(merged);

        Tensor attnResidual = scratch.New(hidShape);
        backend.Add(attnResidual, input, attnProjected);
        scratch.Release(attnProjected);

        // --- FFN sublayer ---

        Tensor ffnNormed = scratch.New(hidShape);
        backend.RmsNorm(ffnNormed, attnResidual, _ffnNormWeight!, _eps);

        Tensor gated;
        if (_gatedFeedForward)
        {
            // GEGLU (v1.1/UMT5): gate = GeLU(x @ wi_0^T), linear = x @ wi_1^T, gated = gate * linear.
            int dFf = (int)_wi0Weight!.Shape[0]; // wi_0 is [dFf, dModel]
            TensorShape ffShape = new TensorShape(batch, seqLen, dFf);

            Tensor gateProj = scratch.New(ffShape);
            backend.Linear(gateProj, ffnNormed, _wi0Weight!, null);
            Tensor linearProj = scratch.New(ffShape);
            backend.Linear(linearProj, ffnNormed, _wi1Weight!, null);
            scratch.Release(ffnNormed);

            Tensor gateActivated = scratch.New(ffShape);
            backend.Gelu(gateActivated, gateProj);
            scratch.Release(gateProj);

            gated = scratch.New(ffShape);
            backend.Mul(gated, gateActivated, linearProj);
            scratch.Release(gateActivated);
            scratch.Release(linearProj);
        }
        else
        {
            // Non-gated (v1.0 DenseReluDense): gated = ReLU(x @ wi^T). MusicGen uses ReLU; the flag would let a
            // GELU-activated non-gated variant share this path if one ever ships.
            int dFf = (int)_wiWeight!.Shape[0]; // wi is [dFf, dModel]
            TensorShape ffShape = new TensorShape(batch, seqLen, dFf);

            Tensor proj = scratch.New(ffShape);
            backend.Linear(proj, ffnNormed, _wiWeight!, null);
            scratch.Release(ffnNormed);

            gated = scratch.New(ffShape);
            if (_useReluActivation) backend.LeakyRelu(gated, proj, 0f); // slope=0 → ReLU
            else backend.Gelu(gated, proj);
            scratch.Release(proj);
        }

        Tensor ffnOutput = scratch.New(hidShape);
        backend.Linear(ffnOutput, gated, _woWeight!, null);
        scratch.Release(gated);

        Tensor output = scratch.New(hidShape);
        backend.Add(output, attnResidual, ffnOutput);
        scratch.Release(attnResidual);
        scratch.Release(ffnOutput);

        return output;
    }

    /// <summary>Builds combined attention mask from position bias and optional padding mask. Position bias is additive to attention scores. Padding mask uses large negative values for masked positions.</summary>
    private Tensor BuildAttentionMask(TensorScratch scratch, Tensor positionBias, Tensor? attentionMask, int batch, int seqLen)
    {
        if (attentionMask is null)
        {
            // Just broadcast position bias to batch size if needed
            if (batch == 1)
                return positionBias;

            // Expand [1, H, S, S] to [B, H, S, S] by copying
            TensorShape maskShape = new TensorShape(batch, _numHeads, seqLen, seqLen);
            Tensor expanded = scratch.New(maskShape);
            float* srcPtr = (float*)positionBias.DataPointer;
            float* dstPtr = (float*)expanded.DataPointer;
            int singleBatchSize = _numHeads * seqLen * seqLen;

            for (int b = 0; b < batch; b++)
            {
                Buffer.MemoryCopy(srcPtr, dstPtr + b * singleBatchSize, singleBatchSize * sizeof(float), singleBatchSize * sizeof(float));
            }
            return expanded;
        }

        // Combine position bias with attention mask
        // attentionMask is [B, seqLen] with 1=attend, 0=mask
        // Convert to [B, 1, 1, seqLen] with 0=attend, -1e9=mask, then add to position bias
        TensorShape combinedShape = new TensorShape(batch, _numHeads, seqLen, seqLen);
        Tensor combined = scratch.New(combinedShape);

        float* biasPtr = (float*)positionBias.DataPointer;
        float* maskPtr = (float*)attentionMask.DataPointer;
        float* outPtr = (float*)combined.DataPointer;
        int headSeqSq = seqLen * seqLen;

        for (int b = 0; b < batch; b++)
        {
            for (int h = 0; h < _numHeads; h++)
            {
                for (int q = 0; q < seqLen; q++)
                {
                    for (int k = 0; k < seqLen; k++)
                    {
                        // Position bias is [1, H, S, S]
                        float bias = biasPtr[h * headSeqSq + q * seqLen + k];
                        // Attention mask is [B, seqLen] — mask the key positions
                        float maskVal = maskPtr[b * seqLen + k];
                        float maskAdditional = maskVal > 0.5f ? 0.0f : -1e9f;
                        outPtr[(b * _numHeads + h) * headSeqSq + q * seqLen + k] = bias + maskAdditional;
                    }
                }
            }
        }

        return combined;
    }
}
