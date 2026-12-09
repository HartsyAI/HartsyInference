using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Dinov2;

/// <summary>DINOv2 ViT backbone. Produces the full token sequence (CLS + register tokens + patch tokens)
/// as <c>[B, seqLen, hidden]</c> — the conditioning that image→3D DiTs cross-attend to. Structure mirrors a
/// standard pre-norm ViT (cf. <c>SiglipVisionEncoder</c>) with two DINOv2-specific additions: a prepended
/// CLS token (+ optional registers) and per-block <b>LayerScale</b> (a learned per-channel γ scaling each
/// sub-layer output before the residual add). All matmuls route through <see cref="IBackend"/>.
/// <para>Position-embedding interpolation (for non-native image sizes) and the giant variant's SwiGLU FFN
/// are not implemented yet — <b>validation-gated</b>; the base/large GELU-MLP variants are the target.</para></summary>
public sealed unsafe class Dinov2VisionEncoder
{
    private readonly Dinov2Preset _preset;
    private readonly Dinov2Layer[] _layers;

    private Tensor? _patchW, _patchB;   // projection.weight [hidden,3,p,p], bias [hidden]
    private Tensor? _clsToken;          // [1,1,hidden]
    private Tensor? _registerTokens;    // [1,regs,hidden] or null
    private Tensor? _posEmb;            // [1, 1+numPatches, hidden]
    private Tensor? _finalLnW, _finalLnB;
    private Tensor? _posEmbInterp;      // cached interpolated pos-embed for the last non-native grid
    private int _posEmbInterpGridH, _posEmbInterpGridW;

    public Dinov2Preset Preset => _preset;
    public int HiddenSize => _preset.HiddenSize;
    public int SequenceLength => _preset.SequenceLength;

    public Dinov2VisionEncoder(Dinov2Preset preset)
    {
        ArgumentNullException.ThrowIfNull(preset);
        if (preset.UsesRotaryPositionEmbedding)
            throw new ArgumentException("DINOv3 presets use RoPE and key names this encoder does not read; use Dinov3VisionEncoder.", nameof(preset));
        _preset = preset;
        _layers = new Dinov2Layer[preset.NumLayers];
        for (int i = 0; i < preset.NumLayers; i++)
            _layers[i] = new Dinov2Layer(preset.HiddenSize, preset.NumHeads, preset.IntermediateSize, preset.LayerNormEps);
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "")
    {
        string p = prefix.Length == 0 ? "" : prefix + ".";
        _patchW = F32(weights[$"{p}embeddings.patch_embeddings.projection.weight"]);
        _patchB = F32(weights[$"{p}embeddings.patch_embeddings.projection.bias"]);
        _clsToken = F32(weights[$"{p}embeddings.cls_token"]);
        _posEmb = F32(weights[$"{p}embeddings.position_embeddings"]);
        if (_preset.NumRegisterTokens > 0 && weights.TryGetValue($"{p}embeddings.register_tokens", out Tensor? reg))
            _registerTokens = F32(reg);
        for (int i = 0; i < _layers.Length; i++) _layers[i].LoadWeights(weights, $"{p}encoder.layer.{i}");
        _finalLnW = F32(weights[$"{p}layernorm.weight"]);
        _finalLnB = F32(weights[$"{p}layernorm.bias"]);
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] head = [_patchW, _patchB, _clsToken, _registerTokens, _posEmb, _finalLnW, _finalLnB];
        foreach (Tensor? t in head) if (t is not null) yield return t;
        foreach (Dinov2Layer l in _layers) foreach (Tensor t in l.EnumerateWeights()) yield return t;
    }

    /// <summary>Encodes preprocessed pixels <c>[B,3,imageSize,imageSize]</c> into the token sequence
    /// <c>[B, seqLen, hidden]</c> (CLS + registers + patches). With <paramref name="applyFinalNorm"/> true
    /// (default) the backbone's final layer norm is applied; set false to return dinov2's <c>x_prenorm</c>
    /// (the block output before <c>norm</c>) — what the TRELLIS conditioner taps.</summary>
    public Tensor Encode(IBackend backend, Tensor pixelValues, bool applyFinalNorm = true)
    {
        if (pixelValues.Shape.Rank != 4 || pixelValues.Shape[1] != 3
            || pixelValues.Shape[2] != _preset.ImageSize || pixelValues.Shape[3] != _preset.ImageSize)
            throw new ArgumentException($"pixelValues must be [B,3,{_preset.ImageSize},{_preset.ImageSize}]; got {pixelValues.Shape}.", nameof(pixelValues));

        int batch = (int)pixelValues.Shape[0];
        int hidden = _preset.HiddenSize, grid = _preset.PatchGrid, numPatches = _preset.NumPatches;

        // 1. Patch embed conv → [B,hidden,grid,grid] → [B,numPatches,hidden].
        Tensor patch = new(new TensorShape(batch, hidden, grid, grid), DType.F32);
        backend.Conv2D(patch, pixelValues, _patchW!, _patchB!, _preset.PatchSize, _preset.PatchSize, 0, 0);
        Tensor flat = patch.Reshape(new TensorShape(batch, hidden, numPatches));
        Tensor patches = new(new TensorShape(batch, numPatches, hidden), DType.F32);
        backend.Transpose2D(patches, flat, hidden, numPatches);
        patch.Dispose();

        // 2. Build [CLS, patches], add position embeddings, then insert registers → [CLS, regs, patches].
        Tensor seq = BuildSequence(batch, hidden, numPatches, patches, _posEmb!);
        patches.Dispose();

        // 3. Transformer layers.
        Tensor h = seq;
        for (int i = 0; i < _layers.Length; i++) { Tensor n = _layers[i].Forward(backend, h); h.Dispose(); h = n; }

        // 4. Final layer norm (skipped for the x_prenorm tap).
        if (!applyFinalNorm) return h;
        Tensor outp = new(h.Shape, DType.F32);
        backend.LayerNorm(outp, h, _finalLnW!, _finalLnB!, _preset.FinalNormEpsilon);
        h.Dispose();
        return outp;
    }

    /// <summary>Encodes pixels <c>[B,3,H,W]</c> (any multiple of <c>PatchSize</c>, square or not) and returns
    /// the token sequences <c>[B, 1+regs+gridH·gridW, hidden]</c> tapped after each block index in
    /// <paramref name="layerIndices"/>, each with the backbone's final layer norm applied — dinov2's
    /// <c>get_intermediate_layers(…, norm=True)</c>, which the Depth-Anything DPT head consumes. Non-native
    /// grids get the position embeddings bicubic-interpolated exactly like dinov2's
    /// <c>interpolate_pos_encoding</c> (offset 0.1, align_corners=False, no antialias).</summary>
    public Tensor[] EncodeIntermediates(IBackend backend, Tensor pixelValues, ReadOnlySpan<int> layerIndices)
    {
        if (pixelValues.Shape.Rank != 4 || pixelValues.Shape[1] != 3
            || pixelValues.Shape[2] % _preset.PatchSize != 0 || pixelValues.Shape[3] % _preset.PatchSize != 0)
            throw new ArgumentException($"pixelValues must be [B,3,H,W] with H,W multiples of {_preset.PatchSize}; got {pixelValues.Shape}.", nameof(pixelValues));

        Tensor seq = Embed(backend, pixelValues);

        int maxIndex = 0;
        foreach (int li in layerIndices)
        {
            if (li < 0 || li >= _layers.Length)
                throw new ArgumentOutOfRangeException(nameof(layerIndices), li, $"Layer index out of range for {_layers.Length}-layer backbone.");
            if (li > maxIndex) maxIndex = li;
        }

        Tensor[] taps = new Tensor[layerIndices.Length];
        int[] indices = layerIndices.ToArray();
        Tensor h = seq;
        for (int i = 0; i <= maxIndex; i++)
        {
            Tensor n = _layers[i].Forward(backend, h);
            h.Dispose();
            h = n;
            for (int t = 0; t < indices.Length; t++)
            {
                if (indices[t] != i) continue;
                Tensor normed = new(h.Shape, DType.F32);
                backend.LayerNorm(normed, h, _finalLnW!, _finalLnB!, _preset.FinalNormEpsilon);
                taps[t] = normed;
            }
        }
        h.Dispose();
        return taps;
    }

    /// <summary>The token sequence <c>[B, 1+regs+gridH·gridW, hidden]</c> that goes into the first block: patch projection, then CLS, registers and the
    /// position embedding (interpolated for a non-native grid). Pixels are <c>[B,3,H,W]</c> with H and W multiples of the patch size. The caller owns it.</summary>
    internal Tensor Embed(IBackend backend, Tensor pixelValues)
    {
        int batch = (int)pixelValues.Shape[0];
        int hidden = _preset.HiddenSize;
        int gridH = (int)pixelValues.Shape[2] / _preset.PatchSize;
        int gridW = (int)pixelValues.Shape[3] / _preset.PatchSize;
        int numPatches = gridH * gridW;

        Tensor patch = new(new TensorShape(batch, hidden, gridH, gridW), DType.F32);
        backend.Conv2D(patch, pixelValues, _patchW!, _patchB!, _preset.PatchSize, _preset.PatchSize, 0, 0);
        Tensor flat = patch.Reshape(new TensorShape(batch, hidden, numPatches));
        Tensor patches = new(new TensorShape(batch, numPatches, hidden), DType.F32);
        backend.Transpose2D(patches, flat, hidden, numPatches);
        patch.Dispose();

        Tensor posEmb = GetPosEmbed(gridH, gridW);
        Tensor seq = BuildSequence(batch, hidden, numPatches, patches, posEmb);
        patches.Dispose();
        return seq;
    }

    /// <summary>The block count.</summary>
    internal int LayerCount => _layers.Length;

    /// <summary>One block, for a model that runs the blocks in its own order (Depth Anything 3's local and global attention).</summary>
    internal Dinov2Layer Layer(int index) => _layers[index];

    /// <summary>The final LayerNorm of <paramref name="x"/> (any rank, hidden last) with <see cref="Dinov2Preset.FinalNormEpsilon"/>. The caller owns the result.</summary>
    internal Tensor FinalNorm(IBackend backend, Tensor x)
    {
        Tensor normed = new(x.Shape, DType.F32);
        backend.LayerNorm(normed, x, _finalLnW!, _finalLnB!, _preset.FinalNormEpsilon);
        return normed;
    }

    /// <summary>Native position embeddings when the grid matches the checkpoint, else the dinov2 bicubic
    /// interpolation (patch grid scaled by <c>(grid+0.1)/nativeGrid</c>, CLS row passed through). Cached per grid.</summary>
    private Tensor GetPosEmbed(int gridH, int gridW)
    {
        int nativePatches = (int)_posEmb!.Shape[1] - 1;
        int nativeGrid = (int)Math.Round(Math.Sqrt(nativePatches));
        if (gridH == gridW && gridH * gridW == nativePatches) return _posEmb;
        if (_posEmbInterp is not null && _posEmbInterpGridH == gridH && _posEmbInterpGridW == gridW) return _posEmbInterp;

        int hidden = _preset.HiddenSize;
        Tensor interp = new(new TensorShape(1, 1 + gridH * gridW, hidden), DType.F32);
        float* src = (float*)_posEmb.DataPointer;   // [1, 1+native², hidden]
        float* dst = (float*)interp.DataPointer;
        for (int c = 0; c < hidden; c++) dst[c] = src[c];

        // dinov2 interpolate_pos_encoding: scale = (grid + 0.1) / nativeGrid, torch bicubic (A=-0.75),
        // half-pixel mapping src = (dst+0.5)/scale - 0.5, index taps clamped to the native grid.
        float scaleH = (gridH + 0.1f) / nativeGrid;
        float scaleW = (gridW + 0.1f) / nativeGrid;
        Span<float> wy = stackalloc float[4];
        Span<float> wx = stackalloc float[4];
        for (int oy = 0; oy < gridH; oy++)
        {
            float sy = (oy + 0.5f) / scaleH - 0.5f;
            int y0 = (int)MathF.Floor(sy);
            CubicWeights(sy - y0, wy);
            for (int ox = 0; ox < gridW; ox++)
            {
                float sx = (ox + 0.5f) / scaleW - 0.5f;
                int x0 = (int)MathF.Floor(sx);
                CubicWeights(sx - x0, wx);
                long dstBase = (1L + (long)oy * gridW + ox) * hidden;
                for (int c = 0; c < hidden; c++)
                {
                    float acc = 0f;
                    for (int ty = 0; ty < 4; ty++)
                    {
                        int yy = Math.Clamp(y0 - 1 + ty, 0, nativeGrid - 1);
                        float row = 0f;
                        for (int tx = 0; tx < 4; tx++)
                        {
                            int xx = Math.Clamp(x0 - 1 + tx, 0, nativeGrid - 1);
                            row += wx[tx] * src[(1L + (long)yy * nativeGrid + xx) * hidden + c];
                        }
                        acc += wy[ty] * row;
                    }
                    dst[dstBase + c] = acc;
                }
            }
        }
        _posEmbInterp?.Dispose();
        _posEmbInterp = interp;
        _posEmbInterpGridH = gridH;
        _posEmbInterpGridW = gridW;
        return interp;
    }

    /// <summary>Keys-cubic convolution weights (A = −0.75, the torch/OpenCV bicubic kernel) for fraction <paramref name="f"/>.</summary>
    internal static void CubicWeights(float f, Span<float> w)
    {
        const float A = -0.75f;
        w[0] = ((A * (f + 1) - 5 * A) * (f + 1) + 8 * A) * (f + 1) - 4 * A;
        w[1] = ((A + 2) * f - (A + 3)) * f * f + 1;
        w[2] = ((A + 2) * (1 - f) - (A + 3)) * (1 - f) * (1 - f) + 1;
        w[3] = 1f - w[0] - w[1] - w[2];
    }

    private Tensor BuildSequence(int batch, int hidden, int numPatches, Tensor patches, Tensor posEmb)
    {
        int regs = _preset.NumRegisterTokens;
        int seqLen = 1 + regs + numPatches;
        Tensor seq = new(new TensorShape(batch, seqLen, hidden), DType.F32);
        float* dp = (float*)seq.DataPointer;
        float* cls = (float*)_clsToken!.DataPointer;     // [1,1,hidden]
        float* pos = (float*)posEmb.DataPointer;         // [1, 1+numPatches, hidden]
        float* pat = (float*)patches.DataPointer;        // [B, numPatches, hidden]
        float* reg = _registerTokens is null ? null : (float*)_registerTokens.DataPointer;

        for (int b = 0; b < batch; b++)
        {
            // CLS at position 0: cls_token + pos[0].
            for (int c = 0; c < hidden; c++) dp[(long)(b * seqLen) * hidden + c] = cls[c] + pos[c];
            // Registers (no positional embedding), positions 1..regs.
            for (int r = 0; r < regs; r++)
                for (int c = 0; c < hidden; c++)
                    dp[((long)(b * seqLen) + 1 + r) * hidden + c] = reg![r * hidden + c];
            // Patches at positions 1+regs.., each + pos[1+patchIdx].
            for (int pi = 0; pi < numPatches; pi++)
            {
                long dstBase = ((long)(b * seqLen) + 1 + regs + pi) * hidden;
                long patBase = ((long)b * numPatches + pi) * hidden;
                long posBase = (long)(1 + pi) * hidden;
                for (int c = 0; c < hidden; c++) dp[dstBase + c] = pat[patBase + c] + pos[posBase + c];
            }
        }
        return seq;
    }

    internal static Tensor F32(Tensor t) => t.DType != DType.F32 ? t.CastTo(DType.F32) : t;
}

/// <summary>One DINOv2 transformer layer: pre-norm self-attention and MLP, each scaled by a learned
/// per-channel LayerScale γ before its residual add.</summary>
internal sealed unsafe class Dinov2Layer
{
    private readonly int _hidden, _numHeads, _headDim, _inter;
    private readonly float _eps;
    private bool _swiglu;
    private Tensor? _n1W, _n1B, _qW, _qB, _kW, _kB, _vW, _vB, _oW, _oB, _ls1;
    private Tensor? _n2W, _n2B, _fc1W, _fc1B, _fc2W, _fc2B, _ls2;
    private Tensor? _swiInW, _swiInB, _swiOutW, _swiOutB;  // SwiGLU FFN (giant variant)
    private Tensor? _qNormW, _qNormB, _kNormW, _kNormB;    // per-head LayerNorm of Q and K (Depth Anything 3's attention blocks), [headDim]
    private AttentionLayer? _attn;

    public Dinov2Layer(int hidden, int numHeads, int inter, float eps)
    {
        _hidden = hidden; _numHeads = numHeads; _headDim = hidden / numHeads; _inter = inter; _eps = eps;
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix)
    {
        _n1W = Dinov2VisionEncoder.F32(w[$"{prefix}.norm1.weight"]); _n1B = Dinov2VisionEncoder.F32(w[$"{prefix}.norm1.bias"]);
        _qW = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.attention.query.weight"]); _qB = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.attention.query.bias"]);
        _kW = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.attention.key.weight"]); _kB = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.attention.key.bias"]);
        _vW = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.attention.value.weight"]); _vB = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.attention.value.bias"]);
        _oW = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.output.dense.weight"]); _oB = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.output.dense.bias"]);
        // LayerScale is DINOv2-specific; plain DINO/DINOv1 (e.g. the TripoSR tokenizer) omits it → identity.
        _ls1 = w.TryGetValue($"{prefix}.layer_scale1.lambda1", out Tensor? ls1) ? Dinov2VisionEncoder.F32(ls1) : null;
        _n2W = Dinov2VisionEncoder.F32(w[$"{prefix}.norm2.weight"]); _n2B = Dinov2VisionEncoder.F32(w[$"{prefix}.norm2.bias"]);
        // Giant uses a SwiGLU FFN (mlp.weights_in/out); base/large use the gelu fc1/fc2 MLP.
        if (w.TryGetValue($"{prefix}.mlp.weights_in.weight", out Tensor? swiIn))
        {
            _swiglu = true;
            _swiInW = Dinov2VisionEncoder.F32(swiIn); _swiInB = Dinov2VisionEncoder.F32(w[$"{prefix}.mlp.weights_in.bias"]);
            _swiOutW = Dinov2VisionEncoder.F32(w[$"{prefix}.mlp.weights_out.weight"]); _swiOutB = Dinov2VisionEncoder.F32(w[$"{prefix}.mlp.weights_out.bias"]);
        }
        else
        {
            _fc1W = Dinov2VisionEncoder.F32(w[$"{prefix}.mlp.fc1.weight"]); _fc1B = Dinov2VisionEncoder.F32(w[$"{prefix}.mlp.fc1.bias"]);
            _fc2W = Dinov2VisionEncoder.F32(w[$"{prefix}.mlp.fc2.weight"]); _fc2B = Dinov2VisionEncoder.F32(w[$"{prefix}.mlp.fc2.bias"]);
        }
        _ls2 = w.TryGetValue($"{prefix}.layer_scale2.lambda1", out Tensor? ls2) ? Dinov2VisionEncoder.F32(ls2) : null;
        // Depth Anything 3 norms each head's Q and K with a LayerNorm(headDim) in its alternating-attention blocks; the other blocks and every other DINOv2 have none.
        if (w.ContainsKey($"{prefix}.attention.q_norm.weight"))
        {
            _qNormW = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.q_norm.weight"]); _qNormB = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.q_norm.bias"]);
            _kNormW = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.k_norm.weight"]); _kNormB = Dinov2VisionEncoder.F32(w[$"{prefix}.attention.k_norm.bias"]);
        }
        _attn = new AttentionLayer(
            new AttentionLayerConfig { Heads = _numHeads, KvHeads = _numHeads, HeadDim = _headDim, ComputeDType = DType.F32 },
            new AttentionLayerWeights
            {
                Query = _qW, QueryBias = _qB, Key = _kW, KeyBias = _kB, Value = _vW, ValueBias = _vB, Output = _oW, OutputBias = _oB,
            });
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] all = [_n1W, _n1B, _qW, _qB, _kW, _kB, _vW, _vB, _oW, _oB, _ls1, _n2W, _n2B, _fc1W, _fc1B, _fc2W, _fc2B, _ls2, _swiInW, _swiInB, _swiOutW, _swiOutB,
            _qNormW, _qNormB, _kNormW, _kNormB];
        foreach (Tensor? t in all) if (t is not null) yield return t;
    }

    public Tensor Forward(IBackend backend, Tensor x)
    {
        int batch = (int)x.Shape[0], seq = (int)x.Shape[1];
        TensorShape shape = new(batch, seq, _hidden);

        Tensor n1 = new(shape, DType.F32); backend.LayerNorm(n1, x, _n1W!, _n1B!, _eps);
        Tensor attn = LayerScale(backend, _attn!.Forward(backend, n1, n1, default), _ls1); n1.Dispose();
        Tensor r1 = new(shape, DType.F32); backend.Add(r1, x, attn); attn.Dispose();

        Tensor n2 = new(shape, DType.F32); backend.LayerNorm(n2, r1, _n2W!, _n2B!, _eps);
        Tensor mlp = LayerScale(backend, Mlp(backend, n2, batch, seq), _ls2); n2.Dispose();
        Tensor r2 = new(shape, DType.F32); backend.Add(r2, r1, mlp); r1.Dispose(); mlp.Dispose();
        return r2;
    }

    /// <summary>True when this block norms Q and K per head (<c>attention.q_norm</c> is in the checkpoint).</summary>
    public bool HasQkNorm => _qNormW is not null;

    /// <summary><see cref="Forward(IBackend, Tensor)"/> with the block's per-head Q/K LayerNorm and, given tables, rotary positions on Q and K. <paramref name="cos"/>
    /// and <paramref name="sin"/> are <c>[B, S, headDim]</c> rotate-half tables (borrowed for the call); both or neither. A block with neither a Q/K norm nor tables is
    /// the plain block.</summary>
    public Tensor Forward(IBackend backend, Tensor x, Tensor? cos, Tensor? sin)
    {
        if ((cos is null) != (sin is null)) throw new ArgumentException("Give both RoPE tables or neither.", nameof(cos));
        if (cos is null && _qNormW is null) return Forward(backend, x);
        int batch = (int)x.Shape[0], seq = (int)x.Shape[1];
        TensorShape shape = new(batch, seq, _hidden);

        Tensor n1 = new(shape, DType.F32); backend.LayerNorm(n1, x, _n1W!, _n1B!, _eps);
        (Tensor q, Tensor k, Tensor v) = _attn!.ProjectSelf(backend, n1, releaseInput: true);
        if (_qNormW is not null)
        {
            q = HeadNorm(backend, q, _qNormW, _qNormB!);
            k = HeadNorm(backend, k, _kNormW!, _kNormB!);
        }
        if (cos is not null)
        {
            QkRotation rotation = new(QkRotationKind.RotateHalf, cos, sin, seq);
            _attn.RotateQk(backend, q, k, new AttentionCallContext { QueryRotation = rotation, KeyRotation = rotation });
        }
        Tensor attended = _attn.Attend(backend, q, k, v, shape, default);
        Tensor attn = LayerScale(backend, _attn.ProjectOutput(backend, attended), _ls1);
        Tensor r1 = new(shape, DType.F32); backend.Add(r1, x, attn); attn.Dispose();

        Tensor n2 = new(shape, DType.F32); backend.LayerNorm(n2, r1, _n2W!, _n2B!, _eps);
        Tensor mlp = LayerScale(backend, Mlp(backend, n2, batch, seq), _ls2); n2.Dispose();
        Tensor r2 = new(shape, DType.F32); backend.Add(r2, r1, mlp); r1.Dispose(); mlp.Dispose();
        return r2;
    }

    // LayerNorm over each head's dims of a token-major [B, S, heads, headDim] tensor (torch's default eps, 1e-5); the input is disposed.
    private static Tensor HeadNorm(IBackend backend, Tensor t, Tensor weight, Tensor bias)
    {
        Tensor o = new(t.Shape, DType.F32);
        backend.LayerNorm(o, t, weight, bias, 1e-5f);
        t.Dispose();
        return o;
    }

    // GPU-resident LayerScale: t[b,s,c] *= gamma[c]. Was a host DataPointer loop that drained the compute stream
    // every block (2×/block × NumLayers → the DINOv2-giant conditioner's dominant cost). AffineBroadcastLastDim
    // (scale-only, shift=null) takes a [D] gamma and applies it to every (b,s) row on-device, for any batch.
    private static Tensor LayerScale(IBackend backend, Tensor t, Tensor? gamma)
    {
        if (gamma is null) return t; // no LayerScale (plain DINO) → identity
        Tensor o = new(t.Shape, DType.F32);
        backend.AffineBroadcastLastDim(o, t, gamma, null);
        t.Dispose();
        return o;
    }

    private Tensor Mlp(IBackend backend, Tensor input, int batch, int seq)
    {
        if (_swiglu)
        {
            // weights_in -> [.,2H], split (x1,x2); silu(x1)*x2; weights_out.
            // GPU-resident SwiGLU: proj[.,2H] → split (x1,x2) → silu(x1)·x2 → weights_out. The old host silu-gate
            // loop read proj.DataPointer, draining the compute stream every block (the sync-h2d-stream-drain disease).
            int twoH = (int)_swiInW!.Shape[0], h2 = twoH / 2;
            TensorShape half = new(batch, seq, h2);
            Tensor proj = new(new TensorShape(batch, seq, twoH), DType.F32); backend.Linear(proj, input, _swiInW!, _swiInB!);
            Tensor x1 = new(half, DType.F32); backend.SliceLastDim(x1, proj, 0);
            Tensor x2 = new(half, DType.F32); backend.SliceLastDim(x2, proj, h2); proj.Dispose();
            Tensor sil = new(half, DType.F32); backend.Silu(sil, x1); x1.Dispose();
            Tensor gated = new(half, DType.F32); backend.Mul(gated, sil, x2); sil.Dispose(); x2.Dispose();
            Tensor outp = new(new TensorShape(batch, seq, _hidden), DType.F32); backend.Linear(outp, gated, _swiOutW!, _swiOutB!); gated.Dispose();
            return outp;
        }
        // Exact-erf GELU: dinov2's Mlp uses nn.GELU() default. The tanh approximation compounds to ~5e-3
        // relative feature error over 24 blocks — too coarse for Depth-Anything parity.
        Tensor f1 = new(new TensorShape(batch, seq, _inter), DType.F32); backend.Linear(f1, input, _fc1W!, _fc1B!);
        Tensor act = new(f1.Shape, DType.F32); backend.GeluErf(act, f1); f1.Dispose();
        Tensor f2 = new(new TensorShape(batch, seq, _hidden), DType.F32); backend.Linear(f2, act, _fc2W!, _fc2B!); act.Dispose();
        return f2;
    }
}
