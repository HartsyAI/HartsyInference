using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Dinov2;

/// <summary>DINOv2 ViT backbone. Produces the full token sequence (CLS + register tokens + patch tokens)
/// as <c>[B, seqLen, hidden]</c> — the conditioning that image→3D DiTs cross-attend to. Structure mirrors a
/// standard pre-norm ViT (cf. <c>SiglipVisionEncoder</c>) with two DINOv2-specific additions: a prepended
/// CLS token (+ optional registers) and per-block <b>LayerScale</b> (a learned per-channel γ scaling each
/// sub-layer output before the residual add). All matmuls route through <see cref="IBackend"/>.
/// <para>F32 tensors are borrowed. Dispose the encoder before closing the checkpoint to release widened
/// copies and any interpolated grid.</para></summary>
public sealed unsafe class Dinov2VisionEncoder : IDinoVisionEncoder
{
    internal const string Family = "DINOv2";
    private readonly Dinov2Preset _preset;
    private readonly Dinov2Layer[] _layers;
    private readonly List<Tensor> _owned = [];
    private bool _loaded, _disposed;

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

    /// <summary>Release previous device weights first. An unsuccessful load leaves the encoder empty.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(weights);
        ReleaseWeights();
        string p = prefix.Length == 0 ? "" : prefix + ".";
        Tensor Take(string key) => CheckpointTensors.RequireF32(weights, Family, p + key, _owned);
        try
        {
            _patchW = Take("embeddings.patch_embeddings.projection.weight");
            _patchB = Take("embeddings.patch_embeddings.projection.bias");
            _clsToken = Take("embeddings.cls_token");
            _posEmb = Take("embeddings.position_embeddings");
            if (_preset.NumRegisterTokens > 0) _registerTokens = Take("embeddings.register_tokens");
            for (int i = 0; i < _layers.Length; i++) _layers[i].LoadWeights(weights, $"{p}encoder.layer.{i}");
            _finalLnW = Take("layernorm.weight");
            _finalLnB = Take("layernorm.bias");
            _loaded = true;
        }
        catch
        {
            ReleaseWeights();
            throw;
        }
    }

    /// <summary>Releases the encoder's private copies. Borrowed tensors stay with their owner.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ReleaseWeights();
    }

    private void ReleaseWeights()
    {
        _loaded = false;
        ReleasePositionCache();
        _patchW = _patchB = _clsToken = _registerTokens = _posEmb = _finalLnW = _finalLnB = null;
        foreach (Dinov2Layer layer in _layers) layer.ReleaseWeights();
        foreach (Tensor copy in _owned) copy.Dispose();
        _owned.Clear();
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] head = [_patchW, _patchB, _clsToken, _registerTokens, _posEmb, _finalLnW, _finalLnB];
        foreach (Tensor? t in head) if (t is not null) yield return t;
        foreach (Dinov2Layer l in _layers) foreach (Tensor t in l.EnumerateWeights()) yield return t;
    }

    Tensor IDinoVisionEncoder.Encode(IBackend backend, Tensor pixels) => Encode(backend, pixels);

    /// <summary>Encodes preprocessed pixels <c>[B,3,imageSize,imageSize]</c> into the token sequence
    /// <c>[B, seqLen, hidden]</c> (CLS + registers + patches). With <paramref name="applyFinalNorm"/> true
    /// (default) the backbone's final layer norm is applied; set false to return dinov2's <c>x_prenorm</c>
    /// (the block output before <c>norm</c>) — what the TRELLIS conditioner taps.</summary>
    public Tensor Encode(IBackend backend, Tensor pixelValues, bool applyFinalNorm = true)
    {
        if (pixelValues.Shape.Rank != 4 || pixelValues.Shape[1] != 3
            || pixelValues.Shape[2] != _preset.ImageSize || pixelValues.Shape[3] != _preset.ImageSize)
            throw new ArgumentException($"pixelValues must be [B,3,{_preset.ImageSize},{_preset.ImageSize}]; got {pixelValues.Shape}.", nameof(pixelValues));

        Tensor h = Embed(backend, pixelValues, interpolate: false);
        try
        {
            foreach (Dinov2Layer layer in _layers)
            {
                Tensor next = layer.Forward(backend, h);
                h.Dispose();
                h = next;
            }
            if (!applyFinalNorm) return h;
            Tensor result = FinalNorm(backend, h);
            h.Dispose();
            return result;
        }
        catch
        {
            h.Dispose();
            throw;
        }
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

        int maxIndex = 0;
        foreach (int li in layerIndices)
        {
            if (li < 0 || li >= _layers.Length)
                throw new ArgumentOutOfRangeException(nameof(layerIndices), li, $"Layer index out of range for {_layers.Length}-layer backbone.");
            if (li > maxIndex) maxIndex = li;
        }

        Tensor[] taps = new Tensor[layerIndices.Length];
        Tensor h = Embed(backend, pixelValues);
        try
        {
            for (int i = 0; i <= maxIndex; i++)
            {
                Tensor next = _layers[i].Forward(backend, h);
                h.Dispose();
                h = next;
                for (int t = 0; t < layerIndices.Length; t++)
                    if (layerIndices[t] == i) taps[t] = FinalNorm(backend, h);
            }
            return taps;
        }
        catch
        {
            foreach (Tensor? tap in taps) tap?.Dispose();
            throw;
        }
        finally { h.Dispose(); }
    }

    /// <summary>The token sequence <c>[B, 1+regs+gridH·gridW, hidden]</c> that goes into the first block: patch projection, then CLS, registers and the
    /// position embedding (interpolated for a non-native grid). Pixels are <c>[B,3,H,W]</c> with H and W multiples of the patch size. The caller owns it.</summary>
    internal Tensor Embed(IBackend backend, Tensor pixelValues, bool interpolate = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_loaded) throw new InvalidOperationException("Load DINOv2 weights before encoding.");
        int batch = (int)pixelValues.Shape[0];
        int hidden = _preset.HiddenSize;
        int gridH = (int)pixelValues.Shape[2] / _preset.PatchSize;
        int gridW = (int)pixelValues.Shape[3] / _preset.PatchSize;
        int numPatches = gridH * gridW;

        using Tensor patches = new(new TensorShape(batch, numPatches, hidden), DType.F32);
        using (Tensor patch = new(new TensorShape(batch, hidden, gridH, gridW), DType.F32))
        {
            backend.Conv2D(patch, pixelValues, _patchW!, _patchB!, _preset.PatchSize, _preset.PatchSize, 0, 0);
            using Tensor flat = patch.Reshape(new TensorShape(batch, hidden, numPatches));
            backend.Transpose2D(patches, flat, hidden, numPatches);
        }
        Tensor posEmb = interpolate ? GetPosEmbed(gridH, gridW) : _posEmb!;
        return BuildSequence(batch, hidden, numPatches, patches, posEmb);
    }

    /// <summary>The block count.</summary>
    internal int LayerCount => _layers.Length;

    /// <summary>One block, for a model that runs the blocks in its own order (Depth Anything 3's local and global attention).</summary>
    internal Dinov2Layer Layer(int index) => _layers[index];

    /// <summary>The final LayerNorm of <paramref name="x"/> (any rank, hidden last) with <see cref="Dinov2Preset.FinalNormEpsilon"/>. The caller owns the result.</summary>
    internal Tensor FinalNorm(IBackend backend, Tensor x)
    {
        Tensor normed = new(x.Shape, DType.F32);
        try
        {
            backend.LayerNorm(normed, x, _finalLnW!, _finalLnB!, _preset.FinalNormEpsilon);
            return normed;
        }
        catch
        {
            normed.Dispose();
            throw;
        }
    }

    /// <summary>Grid in patches of the retained interpolation, if any. A native-size call leaves this cache intact.</summary>
    internal (int Width, int Height)? CachedPositionGrid =>
        _posEmbInterp is null ? null : (_posEmbInterpGridW, _posEmbInterpGridH);

    /// <summary>Release only the interpolated grid. The native grid belongs to the checkpoint.</summary>
    internal void ReleasePositionCache()
    {
        _posEmbInterp?.Dispose();
        _posEmbInterp = null;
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
        float* cls = (float*)_clsToken!.DataPointer;     // [1,1,hidden]
        float* pos = (float*)posEmb.DataPointer;         // [1, 1+numPatches, hidden]
        float* pat = (float*)patches.DataPointer;        // [B, numPatches, hidden]
        float* reg = _registerTokens is null ? null : (float*)_registerTokens.DataPointer;
        Tensor seq = new(new TensorShape(batch, seqLen, hidden), DType.F32);
        float* dp = (float*)seq.DataPointer;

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
    private readonly List<Tensor> _owned = [];
    private Tensor? _n1W, _n1B, _qW, _qB, _kW, _kB, _vW, _vB, _oW, _oB, _ls1;
    private Tensor? _n2W, _n2B, _fc1W, _fc1B, _fc2W, _fc2B, _ls2;
    private Tensor? _swiInW, _swiInB, _swiOutW, _swiOutB;  // SwiGLU FFN (giant variant)
    private Tensor? _qNormW, _qNormB, _kNormW, _kNormB;    // per-head LayerNorm of Q and K (Depth Anything 3's attention blocks), [headDim]
    private AttentionLayer? _attn;

    // torch's nn.LayerNorm default, which Depth Anything 3's Q/K norms use while its blocks use 1e-6.
    private const float QkNormEps = 1e-5f;

    public Dinov2Layer(int hidden, int numHeads, int inter, float eps)
    {
        _hidden = hidden; _numHeads = numHeads; _headDim = hidden / numHeads; _inter = inter; _eps = eps;
    }

    internal void ReleaseWeights()
    {
        _attn = null;
        _swiglu = false;
        _n1W = _n1B = _qW = _qB = _kW = _kB = _vW = _vB = _oW = _oB = _ls1 = null;
        _n2W = _n2B = _fc1W = _fc1B = _fc2W = _fc2B = _ls2 = null;
        _swiInW = _swiInB = _swiOutW = _swiOutB = null;
        _qNormW = _qNormB = _kNormW = _kNormB = null;
        foreach (Tensor copy in _owned) copy.Dispose();
        _owned.Clear();
    }

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix)
    {
        ReleaseWeights();
        try { Bind(w, prefix); }
        catch
        {
            ReleaseWeights();
            throw;
        }
    }

    private void Bind(IReadOnlyDictionary<string, Tensor> w, string prefix)
    {
        Tensor Take(string key) => CheckpointTensors.RequireF32(w, Dinov2VisionEncoder.Family, $"{prefix}.{key}", _owned);
        Tensor? Optional(string key) => CheckpointTensors.OptionalF32(w, Dinov2VisionEncoder.Family, $"{prefix}.{key}", _owned);
        _n1W = Take("norm1.weight"); _n1B = Take("norm1.bias");
        _qW = Take("attention.attention.query.weight"); _qB = Take("attention.attention.query.bias");
        _kW = Take("attention.attention.key.weight"); _kB = Take("attention.attention.key.bias");
        _vW = Take("attention.attention.value.weight"); _vB = Take("attention.attention.value.bias");
        _oW = Take("attention.output.dense.weight"); _oB = Take("attention.output.dense.bias");
        // Plain DINO/DINOv1 (e.g. the TripoSR tokenizer) omits LayerScale.
        _ls1 = Optional("layer_scale1.lambda1");
        _n2W = Take("norm2.weight"); _n2B = Take("norm2.bias");
        _swiInW = Optional("mlp.weights_in.weight");
        _swiglu = _swiInW is not null;
        if (_swiglu)
        {
            _swiInB = Take("mlp.weights_in.bias");
            _swiOutW = Take("mlp.weights_out.weight"); _swiOutB = Take("mlp.weights_out.bias");
        }
        else
        {
            _fc1W = Take("mlp.fc1.weight"); _fc1B = Take("mlp.fc1.bias");
            _fc2W = Take("mlp.fc2.weight"); _fc2B = Take("mlp.fc2.bias");
        }
        _ls2 = Optional("layer_scale2.lambda1");
        // Depth Anything 3 norms each head's Q and K in the alternating-attention blocks.
        _qNormW = Optional("attention.q_norm.weight");
        bool qkNorm = _qNormW is not null;
        if (qkNorm)
        {
            _qNormB = Take("attention.q_norm.bias");
            _kNormW = Take("attention.k_norm.weight"); _kNormB = Take("attention.k_norm.bias");
        }
        _attn = new AttentionLayer(
            new AttentionLayerConfig
            {
                Heads = _numHeads, KvHeads = _numHeads, HeadDim = _headDim, ComputeDType = DType.F32,
                QkNorm = qkNorm ? AttentionQkNorm.PerHeadLayerNorm : AttentionQkNorm.None,
            },
            new AttentionLayerWeights
            {
                Query = _qW, QueryBias = _qB, Key = _kW, KeyBias = _kB, Value = _vW, ValueBias = _vB, Output = _oW, OutputBias = _oB,
                QueryNorm = _qNormW, QueryNormBias = _qNormB, KeyNorm = _kNormW, KeyNormBias = _kNormB, QueryNormEps = QkNormEps, KeyNormEps = QkNormEps,
            });
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] all = [_n1W, _n1B, _qW, _qB, _kW, _kB, _vW, _vB, _oW, _oB, _ls1, _n2W, _n2B, _fc1W, _fc1B, _fc2W, _fc2B, _ls2, _swiInW, _swiInB, _swiOutW, _swiOutB,
            _qNormW, _qNormB, _kNormW, _kNormB];
        foreach (Tensor? t in all) if (t is not null) yield return t;
    }

    public Tensor Forward(IBackend backend, Tensor x, Tensor? cos = null, Tensor? sin = null)
    {
        if ((cos is null) != (sin is null)) throw new ArgumentException("Give both RoPE tables or neither.", nameof(cos));
        // A block with a Q/K norm is one of Depth Anything 3's alternating blocks, whose Q and K are rotated too: without tables it would be run wrongly, so it is refused.
        if (_qNormW is not null && cos is null)
            throw new InvalidOperationException("This block has a Q/K norm and rotates Q and K by position; give it the RoPE tables.");
        int batch = (int)x.Shape[0], seq = (int)x.Shape[1];
        TensorShape shape = new(batch, seq, _hidden);
        AttentionCallContext context = default;
        if (cos is not null)
        {
            QkRotation rotation = new(QkRotationKind.RotateHalf, cos, sin, seq);
            context = new AttentionCallContext { QueryRotation = rotation, KeyRotation = rotation };
        }

        using Tensor r1 = new(shape, DType.F32);
        using (Tensor n1 = new(shape, DType.F32))
        {
            backend.LayerNorm(n1, x, _n1W!, _n1B!, _eps);
            using Tensor attn = _attn!.Forward(backend, n1, n1, context);
            AddResidual(backend, r1, x, attn, _ls1);
        }

        using Tensor n2 = new(shape, DType.F32);
        backend.LayerNorm(n2, r1, _n2W!, _n2B!, _eps);
        using Tensor mlp = Mlp(backend, n2, batch, seq);
        Tensor r2 = new(shape, DType.F32);
        try
        {
            AddResidual(backend, r2, r1, mlp, _ls2);
            return r2;
        }
        catch
        {
            r2.Dispose();
            throw;
        }
    }

    // Keep LayerScale on-device and release its temporary even if the residual add fails.
    private static void AddResidual(IBackend backend, Tensor output, Tensor residual, Tensor branch, Tensor? gamma)
    {
        if (gamma is null)
        {
            backend.Add(output, residual, branch);
            return;
        }
        using Tensor scaled = new(branch.Shape, DType.F32);
        backend.AffineBroadcastLastDim(scaled, branch, gamma, null);
        backend.Add(output, residual, scaled);
    }

    private Tensor Mlp(IBackend backend, Tensor input, int batch, int seq)
    {
        Tensor output = new(new TensorShape(batch, seq, _hidden), DType.F32);
        try
        {
            if (_swiglu)
            {
                int twoH = (int)_swiInW!.Shape[0], h2 = twoH / 2;
                TensorShape half = new(batch, seq, h2);
                using Tensor gated = new(half, DType.F32);
                using (Tensor x2 = new(half, DType.F32))
                using (Tensor sil = new(half, DType.F32))
                {
                    using (Tensor x1 = new(half, DType.F32))
                    {
                        using (Tensor proj = new(new TensorShape(batch, seq, twoH), DType.F32))
                        {
                            backend.Linear(proj, input, _swiInW, _swiInB);
                            backend.SliceLastDim(x1, proj, 0);
                            backend.SliceLastDim(x2, proj, h2);
                        }
                        backend.Silu(sil, x1);
                    }
                    backend.Mul(gated, sil, x2);
                }
                backend.Linear(output, gated, _swiOutW!, _swiOutB);
            }
            else
            {
                // DINOv2 uses exact-erf GELU. The tanh approximation compounds over the blocks.
                using Tensor act = new(new TensorShape(batch, seq, _inter), DType.F32);
                using (Tensor f1 = new(act.Shape, DType.F32))
                {
                    backend.Linear(f1, input, _fc1W!, _fc1B);
                    backend.GeluErf(act, f1);
                }
                backend.Linear(output, act, _fc2W!, _fc2B);
            }
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }
}
