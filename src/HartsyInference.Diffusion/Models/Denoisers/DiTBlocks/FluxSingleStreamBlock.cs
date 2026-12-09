using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>Flux SingleStreamBlock: parallel attention + MLP on a concatenated image+text sequence. Uses a fused linear1 for Q/K/V + MLP input, then combines attention output with GELU(MLP) via linear2. No SD3 equivalent exists.</summary>
public sealed class FluxSingleStreamBlock
{
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _headDim;
    private readonly int _mlpDim;
    private readonly bool _gatedMlp;

    // Modulation: SiLU + Linear → 3 params (shift, scale, gate)
    private readonly AdaLNModulation _modulation;

    // QK-norm
    private readonly QkNorm _normQ;
    private readonly QkNorm _normK;

    // Separate Q/K/V projections (diffusers format) + MLP projection
    private Tensor? _toQWeight, _toQBias;
    private Tensor? _toKWeight, _toKBias;
    private Tensor? _toVWeight, _toVBias;
    private Tensor? _projMlpWeight, _projMlpBias;

    // Gated MLP (Ovis-Image): proj_mlp_up carries the value half, proj_mlp_gate the gate half of the fused MLP input
    private Tensor? _projMlpGateWeight, _projMlpGateBias;

    // Output: proj_out combines attention output + MLP output → hidden
    private Tensor? _projOutWeight, _projOutBias;

    private AttentionLayer? _attention;

    // LayerNorm epsilon on the (possibly damped) residual stream; 1e-6·R² under the F16 damp. Set in LoadWeights.
    private float _lnEps = 1e-6f;

    /// <summary>Creates a FluxSingleStreamBlock.</summary>
    /// <param name="hiddenSize">Model hidden dimension (3072 for Flux.1).</param>
    /// <param name="numHeads">Number of attention heads (24 for Flux.1).</param>
    /// <param name="mlpDim">MLP inner dimension (4 * hiddenSize = 12288).</param>
    /// <param name="qkNormEps">QK-norm RMSNorm epsilon.</param>
    /// <param name="gatedMlp">True for the SwiGLU MLP half (<c>silu(gate) * up</c>, Ovis-Image), false for Flux.1's GELU(tanh).</param>
    public FluxSingleStreamBlock(int hiddenSize, int numHeads, int mlpDim, float qkNormEps = 1e-6f, bool gatedMlp = false)
    {
        _gatedMlp = gatedMlp;
        _hiddenSize = hiddenSize;
        _numHeads = numHeads;
        _headDim = hiddenSize / numHeads;
        _mlpDim = mlpDim;

        _modulation = new AdaLNModulation(hiddenSize, 3);
        _normQ = new QkNorm(_headDim, qkNormEps);
        _normK = new QkNorm(_headDim, qkNormEps);
    }

    /// <summary>Loads weights from named tensors using diffusers naming: single_transformer_blocks.{i}.* </summary>
    /// <param name="branchDamp">Residual-stream damp for the F16 activation path (the exact Chroma recipe — see <see cref="ChromaF16"/>): applied to the block's single branch-output projection. 1.0 = off.</param>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix, float branchDamp = 1.0f)
    {
        _lnEps = 1e-6f * branchDamp * branchDamp;
        _modulation.LoadWeights(
            weights[$"{prefix}.norm.linear.weight"],
            weights[$"{prefix}.norm.linear.bias"]);

        _normQ.LoadWeights(weights[$"{prefix}.attn.norm_q.weight"]);
        _normK.LoadWeights(weights[$"{prefix}.attn.norm_k.weight"]);
        _attention = new AttentionLayer(
            new AttentionLayerConfig
            {
                Heads = _numHeads, KvHeads = _numHeads, HeadDim = _headDim, QkNorm = AttentionQkNorm.PerHead, AllowF16 = true,
                TokenMajorRoute = AttentionRoute.TokenMajor, HeadMajorForSage = true,
            },
            new AttentionNormWeights(_normQ.Weight, _normK.Weight, _normQ.Eps, _normK.Eps));

        // Separate Q/K/V in diffusers format
        _toQWeight = weights[$"{prefix}.attn.to_q.weight"];
        _toKWeight = weights[$"{prefix}.attn.to_k.weight"];
        _toVWeight = weights[$"{prefix}.attn.to_v.weight"];

        // Bias is optional (Flux.1 has bias, Flux.2 does not)
        weights.TryGetValue($"{prefix}.attn.to_q.bias", out _toQBias);
        weights.TryGetValue($"{prefix}.attn.to_k.bias", out _toKBias);
        weights.TryGetValue($"{prefix}.attn.to_v.bias", out _toVBias);

        // MLP projection (gated: the value and gate halves are separate tensors, split at conversion)
        if (_gatedMlp)
        {
            _projMlpWeight = weights[$"{prefix}.proj_mlp_up.weight"];
            weights.TryGetValue($"{prefix}.proj_mlp_up.bias", out _projMlpBias);
            _projMlpGateWeight = weights[$"{prefix}.proj_mlp_gate.weight"];
            weights.TryGetValue($"{prefix}.proj_mlp_gate.bias", out _projMlpGateBias);
        }
        else
        {
            _projMlpWeight = weights[$"{prefix}.proj_mlp.weight"];
            weights.TryGetValue($"{prefix}.proj_mlp.bias", out _projMlpBias);
        }

        // Output projection: [hiddenSize + mlpDim, hiddenSize]
        _projOutWeight = weights[$"{prefix}.proj_out.weight"];
        weights.TryGetValue($"{prefix}.proj_out.bias", out _projOutBias);
        if (branchDamp != 1.0f)
        {
            _projOutWeight.Fp8ScaleFactor *= branchDamp;
            if (_projOutBias is not null)
                _projOutBias = ChromaF16.DampBias(_projOutBias, branchDamp);
        }
    }

    /// <summary>Enumerates all weight tensors for GPU preloading.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor w in _modulation.EnumerateWeights()) yield return w;
        foreach (Tensor w in _normQ.EnumerateWeights()) yield return w;
        foreach (Tensor w in _normK.EnumerateWeights()) yield return w;
        if (_toQWeight is not null) yield return _toQWeight;
        if (_toQBias is not null) yield return _toQBias;
        if (_toKWeight is not null) yield return _toKWeight;
        if (_toKBias is not null) yield return _toKBias;
        if (_toVWeight is not null) yield return _toVWeight;
        if (_toVBias is not null) yield return _toVBias;
        if (_projMlpWeight is not null) yield return _projMlpWeight;
        if (_projMlpBias is not null) yield return _projMlpBias;
        if (_projMlpGateWeight is not null) yield return _projMlpGateWeight;
        if (_projMlpGateBias is not null) yield return _projMlpGateBias;
        if (_projOutWeight is not null) yield return _projOutWeight;
        if (_projOutBias is not null) yield return _projOutBias;
    }

    /// <summary>Forward pass on concatenated [text, image] sequence. Parallel attention + MLP.</summary>
    /// <param name="backend">Compute backend.</param>
    /// <param name="x">Input [B, totalSeqLen, hidden] (text + image concatenated).</param>
    /// <param name="temb">Timestep embedding [B, hidden].</param>
    /// <param name="rope">Precomputed FluxRope.</param>
    /// <returns>Updated x tensor [B, totalSeqLen, hidden].</returns>
    public Tensor Forward(IBackend backend, Tensor x, Tensor temb, FluxRope rope, Tensor? attnBias = null)
    {
        int batch = (int)x.Shape[0];
        int seqLen = (int)x.Shape[1];
        // Activation dtype follows the INPUT (the Chroma/Krea2 pattern; see FluxDoubleStreamBlock.Forward).
        // The MLP tail already ran F16 unconditionally (its own pre-F16-port optimization) — that stays.
        DType act = x.DType;

        TensorShape shape = new TensorShape(batch, seqLen, _hiddenSize);
        // [B, S, H, D] view (byte-identical to [B, S, hidden]) so RmsNorm normalizes over headDim.
        TensorShape headsShape = new TensorShape(batch, seqLen, _numHeads, _headDim);
        TensorShape mlpShape = new TensorShape(batch, seqLen, _mlpDim);

        // ── 1. Modulation: 3 params (shift, scale, gate) ──
        Tensor[] mod = _modulation.Forward(backend, temb);

        // ── 2. LayerNorm (no affine, eps 1e-6) + modulate x*(1+scale)+shift ──
        Tensor modulated = DiTUtils.NormModulate(backend, x, mod[0], mod[1], shape, _lnEps);

        // ── 3. Q/K/V projections + MLP projection (parallel) ──
        Tensor q = new Tensor(headsShape, act);
        backend.Linear(q, modulated, _toQWeight!, _toQBias);
        Tensor k = new Tensor(headsShape, act);
        backend.Linear(k, modulated, _toKWeight!, _toKBias);
        Tensor v = new Tensor(headsShape, act);
        backend.Linear(v, modulated, _toVWeight!, _toVBias);
        // mlpInput / mlpActivated / concatted run at F16. At 1024x1024 these are the three
        // largest activations in the block (213/213/267 MB at F32) and dominate VRAM peak.
        // F16 halves them and lets the next Linear skip its input cast since the joint
        // dtype is already F16. The proj_mlp Linear writes F16 directly into mlpInput;
        // cuBLAS still accumulates in F32 internally so accuracy is preserved.
        // CPU exception: the CPU GEMM/Gelu kernels are F32-only, so the CPU path (parity tests,
        // FluxControlNet reference runs) keeps the MLP tail at the activation dtype.
        // An F32 DiT keeps the MLP tail in F32; an F16 tail would be the last 16-bit path in it.
        DType mlpAct = backend.Device.IsCpu || act == DType.F32 ? act : DType.F16;
        Tensor mlpInput = new Tensor(mlpShape, mlpAct);
        backend.Linear(mlpInput, modulated, _projMlpWeight!, _projMlpBias);
        // `modulated` stays alive until the gate projection below when the MLP is gated.
        if (!_gatedMlp) modulated.Dispose();

        // ── 4-8. QK-norm, RoPE, attention (QK RMS-norm bounds the scores) into [B, S, hidden] ──
        AttentionCallContext context = batch == 1
            ? new AttentionCallContext { Rotation = rope, Bias = attnBias }
            : new AttentionCallContext { HeadMajorRotation = rope, Bias = attnBias };
        Tensor attnFlat = _attention!.Attend(backend, q, k, v, shape, in context);

        // ── 9. GELU(tanh) on MLP input ── (F16 on GPU, matches mlpInput; CudaBackend.Gelu has an F16 path)
        // Gated: silu(gate) * up, with the gate projected from the same modulated input.
        Tensor mlpActivated = new Tensor(mlpShape, mlpAct);
        if (_gatedMlp)
        {
            Tensor gate = new Tensor(mlpShape, mlpAct);
            backend.Linear(gate, modulated, _projMlpGateWeight!, _projMlpGateBias);
            modulated.Dispose();
            Tensor gateActivated = new Tensor(mlpShape, mlpAct);
            backend.Silu(gateActivated, gate);
            gate.Dispose();
            backend.Mul(mlpActivated, gateActivated, mlpInput);
            gateActivated.Dispose();
        }
        else
        {
            backend.Gelu(mlpActivated, mlpInput);
        }
        mlpInput.Dispose();

        // ── 10. Concatenate [attn_out, gelu(mlp)] → proj_out ──
        // An F32 attnFlat is cast to the MLP branch's F16 so the concat operands match (a no-op on F16 and on the CPU).
        Tensor attnFlatCast = Utilities.DtypeCastHelper.EnsureDtype(backend, attnFlat, mlpAct);

        int concatDim = _hiddenSize + _mlpDim;
        TensorShape concatShape = new TensorShape(batch, seqLen, concatDim);
        Tensor concatted = new Tensor(concatShape, mlpAct);
        backend.Concat(concatted, new Tensor[] { attnFlatCast, mlpActivated }, 2);
        attnFlatCast.Dispose();
        mlpActivated.Dispose();

        // proj_out's input is F16 (concatted) and its weight is fp8/F16 — joint resolution
        // picks F16 with no input cast needed. Output stays F32 because the gated residual
        // at the end of the block adds it to x (F32).
        Tensor output = new Tensor(shape, act);
        backend.Linear(output, concatted, _projOutWeight!, _projOutBias);
        concatted.Dispose();

        // ── 11. Gated residual: x = x + gate * output ──
        Tensor result = new Tensor(shape, act);
        backend.GatedResidualLastDim(result, x, output, mod[2]);
        output.Dispose();

        for (int i = 0; i < mod.Length; i++) mod[i].Dispose();

        return result;
    }
}
