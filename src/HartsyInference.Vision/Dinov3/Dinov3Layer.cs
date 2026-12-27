using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Dinov3;

/// <summary>One DINOv3 transformer block: pre-norm RoPE self-attention and an MLP (plain GELU, or SwiGLU when the checkpoint
/// carries <c>mlp.gate_proj</c>, as the ViT-H+ does), each scaled by a learned per-channel LayerScale before its residual add.
/// The key projection has no bias (the reference masks the k-bias). Blocks of multi-view networks built on this layer add a per-head LayerNorm on Q and K before the rotation
/// (<c>attention.q_norm</c>, <c>attention.k_norm</c>) and some run without a rotation at all.</summary>
internal sealed class Dinov3Layer
{
    private readonly int _hidden, _numHeads, _headDim, _inter;
    private readonly float _eps;
    private readonly bool _gated, _qvBias, _qkNorm;
    private readonly Dinov3AttentionPrecision _attention;
    private Tensor? _n1W, _n1B, _ls1, _n2W, _n2B, _fc1W, _fc1B, _fc2W, _fc2B, _ls2;
    private Tensor? _gateW, _gateB;   // SwiGLU only: silu(gate_proj(x)) * up_proj(x)
    private AttentionLayer? _attn;
    private AttentionLayer? _attnHalf;   // the same weights with a 16-bit attention permission; used on CUDA only
    private Tensor? _qW, _qB, _kW, _vW, _vB, _oW, _oB;
    private Tensor? _qNormW, _qNormB, _kNormW, _kNormB;   // per-head LayerNorm of Q and K, when the block has one

    /// <param name="qvBias">Whether the query and value projections carry a bias (every <c>facebook/dinov3</c> checkpoint). False reads none and
    /// refuses a checkpoint that has one, as <paramref name="gated"/> does for the MLP.</param>
    /// <param name="qkNorm">Whether Q and K go through a per-head LayerNorm (weight and bias over the head's dims, epsilon <paramref name="eps"/>) before the rotation.</param>
    public Dinov3Layer(int hidden, int numHeads, int inter, float eps, bool gated, bool qvBias = true, Dinov3AttentionPrecision attention = Dinov3AttentionPrecision.Exact,
        bool qkNorm = false)
    {
        _qkNorm = qkNorm;
        _attention = attention;
        _hidden = hidden; _numHeads = numHeads; _headDim = hidden / numHeads; _inter = inter; _eps = eps; _gated = gated; _qvBias = qvBias;
    }

    /// <summary>Loads one block from the HF DINOv3 layout under <paramref name="prefix"/> (e.g. <c>layer.3</c>). Copies made to widen a 16-bit
    /// tensor join <paramref name="owned"/>, which the caller disposes.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, ICollection<Tensor> owned)
    {
        // Every block tensor is checked against its exact shape before any kernel reads it: a short tensor would otherwise be
        // read through an unchecked pointer in LayerNorm, Linear or the affine broadcast.
        int h = _hidden, i = _inter;
        Tensor Take(string key, params long[] shape) =>
            CheckpointTensors.RequireF32(w, Dinov3VisionEncoder.Family, $"{prefix}.{key}", owned, shape);
        _n1W = Take("norm1.weight", h);
        _n1B = Take("norm1.bias", h);
        _qW = Take("attention.q_proj.weight", h, h);
        _kW = Take("attention.k_proj.weight", h, h);
        _vW = Take("attention.v_proj.weight", h, h);
        if (_qvBias)
        {
            _qB = Take("attention.q_proj.bias", h);
            _vB = Take("attention.v_proj.bias", h);
        }
        else if (w.ContainsKey($"{prefix}.attention.q_proj.bias") || w.ContainsKey($"{prefix}.attention.v_proj.bias"))
        {
            throw new NotSupportedException($"'{prefix}.attention' has a q or v bias but the preset's attention has none; use a preset with AttentionQkvBias.");
        }
        else
        {
            _qB = _vB = null;
        }
        if (_qkNorm)
        {
            _qNormW = Take("attention.q_norm.weight", _headDim);
            _qNormB = Take("attention.q_norm.bias", _headDim);
            _kNormW = Take("attention.k_norm.weight", _headDim);
            _kNormB = Take("attention.k_norm.bias", _headDim);
        }
        else if (w.ContainsKey($"{prefix}.attention.q_norm.weight"))
        {
            throw new NotSupportedException($"'{prefix}.attention' has a q/k norm but the block was built without one.");
        }
        _oW = Take("attention.o_proj.weight", h, h);
        _oB = Take("attention.o_proj.bias", h);
        _ls1 = Take("layer_scale1.lambda1", h);
        _n2W = Take("norm2.weight", h);
        _n2B = Take("norm2.bias", h);
        _fc1W = Take("mlp.up_proj.weight", i, h);
        _fc1B = Take("mlp.up_proj.bias", i);
        _fc2W = Take("mlp.down_proj.weight", h, i);
        _fc2B = Take("mlp.down_proj.bias", h);
        _ls2 = Take("layer_scale2.lambda1", h);
        if (!_gated && w.ContainsKey($"{prefix}.mlp.gate_proj.weight"))
            throw new NotSupportedException($"'{prefix}.mlp.gate_proj.weight' is in the checkpoint but the preset's MLP is the plain GELU one; use a preset with GatedMlp (the ViT-H+).");
        if (_gated)
        {
            _gateW = Take("mlp.gate_proj.weight", i, h);
            _gateB = Take("mlp.gate_proj.bias", i);
        }
        AttentionLayerWeights attentionWeights = new()
        {
            Query = _qW, QueryBias = _qB, Key = _kW, KeyBias = null, Value = _vW, ValueBias = _vB, Output = _oW, OutputBias = _oB,
            QueryNorm = _qNormW, QueryNormBias = _qNormB, KeyNorm = _kNormW, KeyNormBias = _kNormB,
            QueryNormEps = _qkNorm ? _eps : 0f, KeyNormEps = _qkNorm ? _eps : 0f,
        };
        AttentionQkNorm norm = _qkNorm ? AttentionQkNorm.PerHeadLayerNorm : AttentionQkNorm.None;
        _attn = new AttentionLayer(
            new AttentionLayerConfig { Heads = _numHeads, KvHeads = _numHeads, HeadDim = _headDim, ComputeDType = DType.F32, QkNorm = norm }, attentionWeights);
        // A 16-bit permission lets CUDA use cuDNN's fused attention; Vulkan and the CPU keep F32 (Vulkan's flash row would take the same permission and
        // move the F32 bound), so the permissioned layer is only used where the backend is CUDA.
        _attnHalf = _attention == Dinov3AttentionPrecision.Exact ? null : new AttentionLayer(
            new AttentionLayerConfig
            {
                Heads = _numHeads, KvHeads = _numHeads, HeadDim = _headDim, ComputeDType = DType.F32, QkNorm = norm,
                AllowF16 = _attention == Dinov3AttentionPrecision.F16, AllowBf16 = _attention == Dinov3AttentionPrecision.Bf16,
            }, attentionWeights);
    }

    /// <summary>Forgets the block's tensors; whoever holds the copies disposes them.</summary>
    public void ReleaseWeights()
    {
        _n1W = _n1B = _ls1 = _n2W = _n2B = _fc1W = _fc1B = _fc2W = _fc2B = _ls2 = _gateW = _gateB = null;
        _qW = _qB = _kW = _vW = _vB = _oW = _oB = null;
        _qNormW = _qNormB = _kNormW = _kNormB = null;
        _attn = null;
        _attnHalf = null;
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] all = [_n1W, _n1B, _qW, _kW, _vW, _vB, _qB, _oW, _oB, _ls1, _n2W, _n2B, _fc1W, _fc1B, _fc2W, _fc2B, _ls2, _gateW, _gateB, _qNormW, _qNormB, _kNormW, _kNormB];
        foreach (Tensor? t in all) if (t is not null) yield return t;
    }

    /// <summary><paramref name="x"/> <c>[B, S, hidden]</c> through the block; <paramref name="cos"/> and <paramref name="sin"/>
    /// are the <c>[B, S, headDim]</c> RoPE tables, borrowed for the call. Pass neither for a block without a rotation.</summary>
    public Tensor Forward(IBackend backend, Tensor x, Tensor? cos, Tensor? sin)
    {
        if ((cos is null) != (sin is null)) throw new ArgumentException("Give both RoPE tables or neither.", nameof(cos));
        int seq = (int)x.Shape[1];
        AttentionCallContext context = cos is null ? new AttentionCallContext()
            : new AttentionCallContext { QueryRotation = new QkRotation(QkRotationKind.RotateHalf, cos, sin!, seq), KeyRotation = new QkRotation(QkRotationKind.RotateHalf, cos, sin!, seq) };

        Tensor attn;
        using (Tensor n1 = new(new TensorShape(x.Shape[0], seq, _hidden), DType.F32))
        {
            backend.LayerNorm(n1, x, _n1W!, _n1B!, _eps);
            attn = AttentionFor(backend).Forward(backend, n1, n1, context);
        }
        return Residuals(backend, x, attn);
    }

    /// <summary>The first half of <see cref="Forward"/> for attention the caller runs itself: Q, K and V of <c>norm1(x)</c>, token-major
    /// <c>[B, S, heads, headDim]</c>, Q and K rotated by the <c>[B, S, headDim]</c> tables when they are given. The caller owns all three.</summary>
    public (Tensor Q, Tensor K, Tensor V) ProjectAttention(IBackend backend, Tensor x, Tensor? cos, Tensor? sin)
    {
        if ((cos is null) != (sin is null)) throw new ArgumentException("Give both RoPE tables or neither.", nameof(cos));
        Tensor q, k, v;
        using (Tensor n1 = new(x.Shape, DType.F32))
        {
            backend.LayerNorm(n1, x, _n1W!, _n1B!, _eps);
            (q, k, v) = AttentionFor(backend).ProjectSelf(backend, n1, releaseInput: false);
        }
        if (cos is null) return (q, k, v);
        try
        {
            QkRotation rotation = new(QkRotationKind.RotateHalf, cos, sin, (int)x.Shape[1]);
            AttentionFor(backend).RotateQk(backend, q, k, new AttentionCallContext { QueryRotation = rotation, KeyRotation = rotation });
            return (q, k, v);
        }
        catch
        {
            q.Dispose();
            k.Dispose();
            v.Dispose();
            throw;
        }
    }

    /// <summary>The second half of <see cref="Forward"/>: <paramref name="x"/> plus the scaled output projection of <paramref name="attended"/>
    /// (<c>[B, S, hidden]</c>, the attention of <see cref="ProjectAttention"/>'s queries, disposed here), then the MLP residual.</summary>
    public Tensor FinishAttention(IBackend backend, Tensor x, Tensor attended)
    {
        AttentionLayer attention;
        try { attention = AttentionFor(backend); }
        catch
        {
            attended.Dispose();
            throw;
        }
        Tensor attn = attention.ProjectOutput(backend, attended);
        return Residuals(backend, x, attn);
    }

    // Both ordinary and cached attention finish the block in the same order. LayerScale consumes its branch.
    private Tensor Residuals(IBackend backend, Tensor x, Tensor attn)
    {
        int batch = (int)x.Shape[0], seq = (int)x.Shape[1];
        TensorShape shape = new(batch, seq, _hidden);
        using Tensor r1 = new(shape, DType.F32);
        using (Tensor scaled = LayerScale(backend, attn, _ls1!))
            backend.Add(r1, x, scaled);
        Tensor mlp;
        using (Tensor n2 = new(shape, DType.F32))
        {
            backend.LayerNorm(n2, r1, _n2W!, _n2B!, _eps);
            mlp = LayerScale(backend, Mlp(backend, n2, batch, seq), _ls2!);
        }
        using (mlp)
        {
            Tensor r2 = new(shape, DType.F32);
            try
            {
                backend.Add(r2, r1, mlp);
                return r2;
            }
            catch
            {
                r2.Dispose();
                throw;
            }
        }
    }

    /// <summary>The attention layer of this block, for callers that attend over their own key/value rows.</summary>
    /// <summary>The block's attention for <paramref name="backend"/>: the 16-bit permissioned one on CUDA when the encoder asked for it, else the exact one.</summary>
    public AttentionLayer AttentionFor(IBackend backend) =>
        _attnHalf is not null && backend.Device.IsCuda ? _attnHalf : _attn ?? throw new InvalidOperationException("Load the block's weights first.");

    // t[b,s,c] *= gamma[c], on the backend for any batch: AffineBroadcastLastDim takes a [D] scale and applies it to every row of [B, S, D],
    // so a batch of frames needs no host loop (which would pull a resident tensor back to the host and push it up again).
    private static Tensor LayerScale(IBackend backend, Tensor t, Tensor gamma)
    {
        using (t)
        {
            Tensor o = new(t.Shape, DType.F32);
            try
            {
                backend.AffineBroadcastLastDim(o, t, gamma, null);
                return o;
            }
            catch
            {
                o.Dispose();
                throw;
            }
        }
    }

    // Plain MLP with the exact-erf GELU that nn.GELU() uses in the reference, or SwiGLU (silu(gate) * up) for a gated checkpoint.
    private Tensor Mlp(IBackend backend, Tensor input, int batch, int seq)
    {
        using Tensor act = new(new TensorShape(batch, seq, _inter), DType.F32);
        using (Tensor f1 = new(act.Shape, DType.F32))
        {
            backend.Linear(f1, input, _fc1W!, _fc1B!);
            if (_gateW is null)
            {
                backend.GeluErf(act, f1);
            }
            else
            {
                // In place on the gate, so only f1, gate and act are alive together.
                using Tensor gate = new(f1.Shape, DType.F32);
                backend.Linear(gate, input, _gateW, _gateB!);
                backend.Silu(gate, gate);
                backend.Mul(act, gate, f1);
            }
        }
        Tensor f2 = new(new TensorShape(batch, seq, _hidden), DType.F32);
        try
        {
            backend.Linear(f2, act, _fc2W!, _fc2B!);
            return f2;
        }
        catch
        {
            f2.Dispose();
            throw;
        }
    }
}
