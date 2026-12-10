using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

namespace HartsyInference.Diffusion.Models.TextEncoders;

/// <summary>Qwen3-VL vision tower (<c>Qwen3VLVisionModel</c>). Turns preprocessed image patches into merged image
/// tokens for the Qwen3-VL language stream, and produces the Qwen3-VL <b>deepstack</b> feature taps.
///
/// <para>Pipeline: patch-embed (<c>Linear</c> over the flattened conv kernel) + bilinear-interpolated learned position
/// embedding → <see cref="Qwen3VlVisionConfig.Depth"/> full-attention blocks (LayerNorm, 2D split-half RoPE, gelu MLP)
/// → at the deepstack layers, a post-shuffle merger produces a deepstack feature set → a final merger projects each
/// <c>spatial_merge²</c> block to the LM hidden size.</para>
///
/// <para>Single still image per call (the documented Boogu edit scope): attention is full over all patches (no
/// windowing — Qwen3-VL uses per-image full attention). Structural; numeric parity pending (docs/Research/BOOGU_IMAGE.md §10).</para></summary>
public sealed unsafe class Qwen3VlVisionEncoder : IDisposable
{
    private readonly Qwen3VlVisionConfig _config;
    private readonly VisionBlock[] _blocks;
    private readonly Merger _merger;
    private readonly Merger[] _deepstackMergers;
    private readonly UnifiedMerger? _unified;

    private Tensor? _patchEmbedWeight, _patchEmbedBias;
    private Tensor? _posEmbedWeight;
    private int _disposed;

    /// <summary>Result of a vision forward.</summary>
    public sealed class VisionOutput
    {
        /// <summary>Merged image tokens <c>[numMergedTokens, OutHiddenSize]</c> for the LM image positions.</summary>
        public required Tensor MergedTokens { get; init; }
        /// <summary>One deepstack feature tensor per deepstack layer, each <c>[numMergedTokens, OutHiddenSize]</c>.</summary>
        public required Tensor[] DeepstackFeatures { get; init; }
        /// <summary>Number of merged image tokens (= numPatches / spatial_merge²).</summary>
        public required int NumMergedTokens { get; init; }
    }

    public Qwen3VlVisionEncoder(Qwen3VlVisionConfig config)
    {
        _config = config;
        _blocks = new VisionBlock[config.Depth];
        for (int i = 0; i < config.Depth; i++)
            _blocks[i] = new VisionBlock(config);
        _merger = new Merger(config, postShuffleNorm: false);
        _unified = config.UnifiedDeepstackMerger ? new UnifiedMerger(config) : null;
        _deepstackMergers = new Merger[_unified is null ? config.DeepstackVisualIndexes.Length : 0];
        for (int i = 0; i < _deepstackMergers.Length; i++)
            _deepstackMergers[i] = new Merger(config, postShuffleNorm: true);
    }

    /// <summary>Loads vision-tower weights (bare keys after the converter strips the <c>visual.</c> prefix).</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w)
    {
        Tensor proj = w["patch_embed.proj.weight"]; // [hidden, in_ch, temporal, patch, patch]
        _patchEmbedWeight = ReshapeConvToLinear(proj, _config.HiddenSize, _config.PatchEmbedInDim);
        _patchEmbedBias = w["patch_embed.proj.bias"];
        _posEmbedWeight = TensorCasts.EnsureF32(w["pos_embed.weight"]);

        for (int i = 0; i < _blocks.Length; i++) _blocks[i].LoadWeights(w, $"blocks.{i}");
        if (_unified is not null)
        {
            _unified.LoadWeights(w, "merger");
        }
        else
        {
            _merger.LoadWeights(w, "merger");
            for (int i = 0; i < _deepstackMergers.Length; i++)
                _deepstackMergers[i].LoadWeights(w, $"deepstack_merger_list.{i}");
        }
        // The tower's tokens are spliced into the language model's prompt, so it keeps the same route as the encoder it feeds.
        TextEncoderTensorHelpers.KeepOffNativeFp8Gemm(EnumerateWeights());
    }

    /// <summary>Enumerates all weight tensors for GPU preload.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        if (_patchEmbedWeight is not null) yield return _patchEmbedWeight;
        if (_patchEmbedBias is not null) yield return _patchEmbedBias;
        if (_posEmbedWeight is not null) yield return _posEmbedWeight;
        foreach (VisionBlock b in _blocks) foreach (Tensor t in b.EnumerateWeights()) yield return t;
        foreach (Tensor t in _merger.EnumerateWeights()) yield return t;
        foreach (Merger m in _deepstackMergers) foreach (Tensor t in m.EnumerateWeights()) yield return t;
        if (_unified is not null) foreach (Tensor t in _unified.EnumerateWeights()) yield return t;
    }

    /// <summary>Runs the vision tower on preprocessed patches <c>[numPatches, patchEmbedInDim]</c> with grid
    /// <c>(t, h, w)</c> in patch units (single image, t = 1).</summary>
    /// <remarks>Every intermediate is released on every exit, a fault or a cancel inside an op included; only the
    /// returned merged tokens and deepstack features outlive the call, and the caller owns them.</remarks>
    public VisionOutput Forward(IBackend backend, Tensor pixelValues, int gridT, int gridH, int gridW)
    {
        ThrowIfDisposed();
        int seq = (int)pixelValues.Shape[0];
        int hidden = _config.HiddenSize;
        int merge = _config.SpatialMergeSize;
        using Scratch scratch = new();

        // 1. patch embed (Linear) — treat as [1, seq, hidden].
        Tensor h0 = scratch.Add(new Tensor(new TensorShape(1, seq, hidden), DType.F32));
        Tensor patches = scratch.Add(Reshape2dTo3d(pixelValues));
        backend.Linear(h0, patches, _patchEmbedWeight!, _patchEmbedBias);
        scratch.Free(patches);

        // 2. + bilinear-interpolated learned position embedding.
        AddPositionEmbedding(h0, gridT, gridH, gridW);

        // 3. 2D RoPE table (split-half), per token in merge-block order.
        (float[] ropeCos, float[] ropeSin) = BuildVisionRope(gridT, gridH, gridW);

        // 4. blocks + deepstack taps. A unified merger keeps each raw tap alive as one of its input streams.
        Tensor hidden3d = h0;
        bool hiddenIsTap = false;
        Tensor[] deepstack = new Tensor[_deepstackMergers.Length];
        Tensor[]? rawTaps = _unified is null ? null : new Tensor[_config.DeepstackVisualIndexes.Length];
        for (int i = 0; i < _blocks.Length; i++)
        {
            Tensor next = scratch.Add(_blocks[i].Forward(backend, hidden3d, ropeCos, ropeSin, seq));
            if (!hiddenIsTap) scratch.Free(hidden3d);
            hidden3d = next;
            hiddenIsTap = false;
            int tapPos = Array.IndexOf(_config.DeepstackVisualIndexes, i);
            if (tapPos < 0) continue;
            if (rawTaps is not null)
            {
                rawTaps[tapPos] = next;
                hiddenIsTap = true;
            }
            else
            {
                deepstack[tapPos] = scratch.Add(_deepstackMergers[tapPos].Forward(backend, hidden3d, seq, merge));
            }
        }

        Tensor merged;
        if (_unified is not null)
        {
            Tensor[] streams = [hidden3d, .. rawTaps!];
            merged = scratch.Add(_unified.Forward(backend, streams, seq, merge));
            foreach (Tensor tap in rawTaps!) scratch.Free(tap);
        }
        else
        {
            merged = scratch.Add(_merger.Forward(backend, hidden3d, seq, merge));
        }
        if (!hiddenIsTap) scratch.Free(hidden3d);

        foreach (Tensor feature in deepstack)
        {
            if (feature is not null) scratch.Keep(feature);
        }
        return new VisionOutput
        {
            MergedTokens = scratch.Keep(merged),
            DeepstackFeatures = deepstack,
            NumMergedTokens = seq / (merge * merge),
        };
    }

    /// <summary>The tensors a forward holds: each is disposed exactly once, by <see cref="Free"/> or, on any exit that
    /// did not <see cref="Keep"/> it, by <see cref="Dispose"/>.</summary>
    private sealed class Scratch : IDisposable
    {
        private readonly List<Tensor> _live = [];

        public Tensor Add(Tensor tensor)
        {
            _live.Add(tensor);
            return tensor;
        }

        /// <summary>Disposes <paramref name="tensor"/> now; a tensor already freed or kept is left alone.</summary>
        public void Free(Tensor tensor)
        {
            if (Remove(tensor)) tensor.Dispose();
        }

        /// <summary>Stops tracking <paramref name="tensor"/>: it is returned, or another call has taken it over.</summary>
        public Tensor Keep(Tensor tensor)
        {
            Remove(tensor);
            return tensor;
        }

        private bool Remove(Tensor tensor)
        {
            int index = _live.FindIndex(t => ReferenceEquals(t, tensor));
            if (index < 0) return false;
            _live.RemoveAt(index);
            return true;
        }

        public void Dispose()
        {
            for (int i = _live.Count - 1; i >= 0; i--) _live[i].Dispose();
            _live.Clear();
        }
    }

    private void AddPositionEmbedding(Tensor h, int gridT, int gridH, int gridW)
    {
        int hidden = _config.HiddenSize;
        int side = _config.NumGridPerSide;
        int merge = _config.SpatialMergeSize;
        float* dst = (float*)h.DataPointer;
        float* pos = (float*)_posEmbedWeight!.DataPointer;

        // linspace(0, side-1, n)
        static double Lin(int i, int n, int side) => n == 1 ? 0.0 : i * (double)(side - 1) / (n - 1);

        int token = 0;
        for (int t = 0; t < gridT; t++)
            for (int hb = 0; hb < gridH / merge; hb++)
                for (int wb = 0; wb < gridW / merge; wb++)
                    for (int mh = 0; mh < merge; mh++)
                        for (int mw = 0; mw < merge; mw++)
                        {
                            int r = hb * merge + mh;
                            int c = wb * merge + mw;
                            double hy = Lin(r, gridH, side);
                            double wx = Lin(c, gridW, side);
                            int hf = (int)Math.Floor(hy), wf = (int)Math.Floor(wx);
                            int hc = Math.Min(hf + 1, side - 1), wc = Math.Min(wf + 1, side - 1);
                            hf = Math.Clamp(hf, 0, side - 1); wf = Math.Clamp(wf, 0, side - 1);
                            double fh = hy - Math.Floor(hy), fw = wx - Math.Floor(wx);
                            long i00 = (long)(hf * side + wf), i01 = (long)(hf * side + wc);
                            long i10 = (long)(hc * side + wf), i11 = (long)(hc * side + wc);
                            float w00 = (float)((1 - fh) * (1 - fw)), w01 = (float)((1 - fh) * fw);
                            float w10 = (float)(fh * (1 - fw)), w11 = (float)(fh * fw);
                            long dstOff = (long)token * hidden;
                            for (int d = 0; d < hidden; d++)
                                dst[dstOff + d] +=
                                    w00 * pos[i00 * hidden + d] + w01 * pos[i01 * hidden + d] +
                                    w10 * pos[i10 * hidden + d] + w11 * pos[i11 * hidden + d];
                            token++;
                        }
    }

    private (float[] cos, float[] sin) BuildVisionRope(int gridT, int gridH, int gridW)
    {
        int headDim = _config.HeadDim;          // 72
        int ropeDim = headDim / 2;              // 36 (the dim passed to the vision rotary)
        int half = ropeDim / 2;                 // 18 freqs per axis
        int seq = gridT * gridH * gridW;
        int merge = _config.SpatialMergeSize;
        const double theta = 10000.0;

        double[] invFreq = new double[half];
        for (int j = 0; j < half; j++)
            invFreq[j] = 1.0 / Math.Pow(theta, (double)(2 * j) / ropeDim);

        // Split-half table sized [seq * (headDim/2)] = [seq * ropeDim]; cos[token*ropeDim + k].
        float[] cos = new float[(long)seq * ropeDim];
        float[] sin = new float[(long)seq * ropeDim];
        int token = 0;
        for (int t = 0; t < gridT; t++)
            for (int hb = 0; hb < gridH / merge; hb++)
                for (int wb = 0; wb < gridW / merge; wb++)
                    for (int mh = 0; mh < merge; mh++)
                        for (int mw = 0; mw < merge; mw++)
                        {
                            int row = hb * merge + mh;
                            int col = wb * merge + mw;
                            long baseOff = (long)token * ropeDim;
                            for (int j = 0; j < half; j++)
                            {
                                double ar = row * invFreq[j];
                                cos[baseOff + j] = (float)Math.Cos(ar);
                                sin[baseOff + j] = (float)Math.Sin(ar);
                                double ac = col * invFreq[j];
                                cos[baseOff + half + j] = (float)Math.Cos(ac);
                                sin[baseOff + half + j] = (float)Math.Sin(ac);
                            }
                            token++;
                        }
        return (cos, sin);
    }

    private static Tensor Reshape2dTo3d(Tensor t)
    {
        // [N, D] viewed as [1, N, D] without copy semantics — allocate a view-like 3D tensor sharing data is not
        // available, so wrap by constructing a 3D tensor over the same data via a shallow copy.
        Tensor outp = new Tensor(new TensorShape(1, t.Shape[0], t.Shape[1]), DType.F32);
        try
        {
            long bytes = t.Shape.ElementCount * sizeof(float);
            Buffer.MemoryCopy((void*)t.DataPointer, (void*)outp.DataPointer, bytes, bytes);
            return outp;
        }
        catch
        {
            outp.Dispose();
            throw;
        }
    }

    /// <summary>Relabels the conv weight as the linear <c>[outDim, inDim]</c> it is multiplied as. Any rank works —
    /// safetensors ship rank 5, a GGUF build folds the leading pair to rank 4, and the tests build it already flat —
    /// because row-major they are all the same bytes; what may never differ is the element COUNT, since this copies a
    /// fixed span and a short source would silently serve a truncated weight.</summary>
    internal static Tensor ReshapeConvToLinear(Tensor conv, int outDim, int inDim)
    {
        if (conv.ElementCount != (long)outDim * inDim)
            throw new InvalidOperationException(
                $"Vision patch embedding {conv.Shape} holds {conv.ElementCount} elements; the tower expects "
                + $"{(long)outDim * inDim} for a [{outDim}, {inDim}] projection.");
        // A GGUF build can carry this weight block-quantized, and CastTo refuses a quantized source by design:
        // decoding a block layout is the dequantizer's job, not a dtype conversion's. Same call, for the same
        // reason, as the DiT's norm promotion in MiniMaxH3Recipe.
        Tensor src = conv.DType.IsQuantized
            ? ModelAssets.Gguf.GgufDequantizer.Dequantize(conv, DType.F32) : TensorCasts.EnsureF32(conv);
        Tensor outp = new Tensor(new TensorShape(outDim, inDim), DType.F32);
        long bytes = (long)outDim * inDim * sizeof(float);
        Buffer.MemoryCopy((void*)src.DataPointer, (void*)outp.DataPointer, bytes, bytes);
        if (!ReferenceEquals(src, conv)) src.Dispose();
        return outp;
    }

    private void ThrowIfDisposed() =>
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            // The patch embedding is the encoder's own F32 copy (ReshapeConvToLinear); the bias and position table are the caller's.
            _patchEmbedWeight?.Dispose();
            _patchEmbedWeight = _patchEmbedBias = _posEmbedWeight = null;
        }
        GC.SuppressFinalize(this);
    }

    // ── vision transformer block ──
    private sealed unsafe class VisionBlock
    {
        private readonly Qwen3VlVisionConfig _c;
        private readonly AttentionLayer _attention;
        private Tensor? _norm1W, _norm1B, _norm2W, _norm2B;
        private Tensor? _qkvW, _qkvB, _projW, _projB;
        private Tensor? _fc1W, _fc1B, _fc2W, _fc2B;

        public VisionBlock(Qwen3VlVisionConfig c)
        {
            _c = c;
            _attention = new(new AttentionLayerConfig { Heads = c.NumHeads, KvHeads = c.NumHeads, HeadDim = c.HeadDim });
        }

        public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string p)
        {
            _norm1W = TensorCasts.EnsureF32(w[$"{p}.norm1.weight"]); _norm1B = TensorCasts.EnsureF32(w[$"{p}.norm1.bias"]);
            _norm2W = TensorCasts.EnsureF32(w[$"{p}.norm2.weight"]); _norm2B = TensorCasts.EnsureF32(w[$"{p}.norm2.bias"]);
            _qkvW = w[$"{p}.attn.qkv.weight"]; _qkvB = w[$"{p}.attn.qkv.bias"];
            _projW = w[$"{p}.attn.proj.weight"]; _projB = w[$"{p}.attn.proj.bias"];
            _fc1W = w[$"{p}.mlp.linear_fc1.weight"]; _fc1B = w[$"{p}.mlp.linear_fc1.bias"];
            _fc2W = w[$"{p}.mlp.linear_fc2.weight"]; _fc2B = w[$"{p}.mlp.linear_fc2.bias"];
        }

        public IEnumerable<Tensor> EnumerateWeights()
        {
            foreach (Tensor? t in new[] { _norm1W, _norm1B, _norm2W, _norm2B, _qkvW, _qkvB, _projW, _projB, _fc1W, _fc1B, _fc2W, _fc2B })
                if (t is not null) yield return t;
        }

        public Tensor Forward(IBackend backend, Tensor hidden, float[] ropeCos, float[] ropeSin, int seq)
        {
            int H = _c.HiddenSize, heads = _c.NumHeads, hd = _c.HeadDim;
            TensorShape hShape = new TensorShape(1, seq, H);

            using Scratch s = new();

            // attn = proj(SDPA(rope(qkv(norm1(x)))))
            Tensor n1 = s.Add(new Tensor(hShape, DType.F32));
            backend.LayerNorm(n1, hidden, _norm1W!, _norm1B!, _c.NormEps);
            Tensor qkv = s.Add(new Tensor(new TensorShape(1, seq, 3 * H), DType.F32));
            backend.Linear(qkv, n1, _qkvW!, _qkvB);
            s.Free(n1);

            Tensor q = s.Add(new Tensor(hShape, DType.F32));
            Tensor k = s.Add(new Tensor(hShape, DType.F32));
            Tensor v = s.Add(new Tensor(hShape, DType.F32));
            SplitQkv(qkv, q, k, v, seq, H);
            s.Free(qkv);

            Tensor qMh = s.Add(DiTUtils.ReshapeToMultiHead(q, 1, seq, heads, hd));
            Tensor kMh = s.Add(DiTUtils.ReshapeToMultiHead(k, 1, seq, heads, hd));
            Tensor vMh = s.Add(DiTUtils.ReshapeToMultiHead(v, 1, seq, heads, hd));
            s.Free(q); s.Free(k); s.Free(v);
            ApplyRopeSplitHalf(qMh, ropeCos, ropeSin, heads, seq, hd);
            ApplyRopeSplitHalf(kMh, ropeCos, ropeSin, heads, seq, hd);

            // The operands stay this block's to release (a fault inside the call can come before it would take them over);
            // the call's own release after it runs is the same disposal, done here.
            Tensor attn = s.Add(_attention.AttendHeadMajorOperands(backend, qMh, kMh, vMh, default, OperandOwnership.None));
            s.Free(qMh); s.Free(kMh); s.Free(vMh);

            Tensor attnFlat = s.Add(DiTUtils.ReshapeFromMultiHead(attn, 1, seq, heads, hd));
            s.Free(attn);
            Tensor proj = s.Add(new Tensor(hShape, DType.F32));
            backend.Linear(proj, attnFlat, _projW!, _projB);
            s.Free(attnFlat);

            Tensor afterAttn = s.Add(new Tensor(hShape, DType.F32));
            backend.Add(afterAttn, hidden, proj);
            s.Free(proj);

            // mlp = fc2(gelu(fc1(norm2(x))))
            Tensor n2 = s.Add(new Tensor(hShape, DType.F32));
            backend.LayerNorm(n2, afterAttn, _norm2W!, _norm2B!, _c.NormEps);
            Tensor fc1 = s.Add(new Tensor(new TensorShape(1, seq, _c.IntermediateSize), DType.F32));
            backend.Linear(fc1, n2, _fc1W!, _fc1B);
            s.Free(n2);
            Tensor act = s.Add(new Tensor(new TensorShape(1, seq, _c.IntermediateSize), DType.F32));
            backend.Gelu(act, fc1);
            s.Free(fc1);
            Tensor fc2 = s.Add(new Tensor(hShape, DType.F32));
            backend.Linear(fc2, act, _fc2W!, _fc2B);
            s.Free(act);

            Tensor outp = s.Add(new Tensor(hShape, DType.F32));
            backend.Add(outp, afterAttn, fc2);
            s.Free(afterAttn); s.Free(fc2);
            return s.Keep(outp);
        }

        private static void SplitQkv(Tensor qkv, Tensor q, Tensor k, Tensor v, int seq, int H)
        {
            float* src = (float*)qkv.DataPointer;
            float* qp = (float*)q.DataPointer, kp = (float*)k.DataPointer, vp = (float*)v.DataPointer;
            for (int s = 0; s < seq; s++)
            {
                long b = (long)s * 3 * H;
                Buffer.MemoryCopy(src + b, qp + (long)s * H, H * sizeof(float), H * sizeof(float));
                Buffer.MemoryCopy(src + b + H, kp + (long)s * H, H * sizeof(float), H * sizeof(float));
                Buffer.MemoryCopy(src + b + 2 * H, vp + (long)s * H, H * sizeof(float), H * sizeof(float));
            }
        }

        private static void ApplyRopeSplitHalf(Tensor x, float[] cos, float[] sin, int heads, int seq, int headDim)
        {
            int half = headDim / 2;
            float* p = (float*)x.DataPointer;
            for (int h = 0; h < heads; h++)
                for (int s = 0; s < seq; s++)
                {
                    long off = ((long)h * seq + s) * headDim;
                    int posOff = s * half;
                    for (int i = 0; i < half; i++)
                    {
                        float c = cos[posOff + i], si = sin[posOff + i];
                        float a = p[off + i], b2 = p[off + i + half];
                        p[off + i] = a * c - b2 * si;
                        p[off + i + half] = b2 * c + a * si;
                    }
                }
        }
    }

    // ── patch merger (final + deepstack post-shuffle variants) ──
    /// <summary>MOSS-VL's merger. Each stream (the last block, then the raw taps in index order) gets its own
    /// LayerNorm per token; the normalized streams are concatenated per token, four consecutive tokens form one merge
    /// block, and one exact-GELU MLP projects each block. Host-staged like <see cref="Merger"/>.</summary>
    private sealed unsafe class UnifiedMerger
    {
        private readonly Qwen3VlVisionConfig _c;
        private readonly int _streams;
        private readonly Tensor?[] _normW, _normB;
        private Tensor? _fc1W, _fc1B, _fc2W, _fc2B;

        public UnifiedMerger(Qwen3VlVisionConfig c)
        {
            _c = c;
            _streams = 1 + c.DeepstackVisualIndexes.Length;
            _normW = new Tensor?[_streams];
            _normB = new Tensor?[_streams];
        }

        public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string p)
        {
            for (int s = 0; s < _streams; s++)
            {
                _normW[s] = TensorCasts.EnsureF32(w[$"{p}.norms.{s}.weight"]);
                _normB[s] = TensorCasts.EnsureF32(w[$"{p}.norms.{s}.bias"]);
            }
            _fc1W = w[$"{p}.linear_fc1.weight"]; _fc1B = w[$"{p}.linear_fc1.bias"];
            _fc2W = w[$"{p}.linear_fc2.weight"]; _fc2B = w[$"{p}.linear_fc2.bias"];
        }

        public IEnumerable<Tensor> EnumerateWeights()
        {
            foreach (Tensor? t in _normW.Concat(_normB).Append(_fc1W).Append(_fc1B).Append(_fc2W).Append(_fc2B))
                if (t is not null) yield return t;
        }

        /// <summary>Merges the <c>[seq, H]</c> streams into <c>[seq / merge², OutHiddenSize]</c>.</summary>
        public Tensor Forward(IBackend backend, Tensor[] streams, int seq, int merge)
        {
            if (streams.Length != _streams)
                throw new ArgumentException($"The unified merger takes {_streams} streams; got {streams.Length}.", nameof(streams));
            int hidden = _c.HiddenSize;
            int numMerged = seq / (merge * merge);
            int perToken = hidden * _streams;
            int mergedDim = perToken * merge * merge;

            // Row-major [seq, perToken] and [numMerged, mergedDim] are the same bytes, so the concatenation is written
            // straight into the grouped layout.
            using Scratch scratch = new();
            Tensor grouped = scratch.Add(new Tensor(new TensorShape(1, numMerged, mergedDim), DType.F32));
            Tensor normed = scratch.Add(new Tensor(new TensorShape(1, seq, hidden), DType.F32));
            float* dst = (float*)grouped.DataPointer;
            long rowBytes = (long)hidden * sizeof(float);
            for (int s = 0; s < _streams; s++)
            {
                backend.LayerNorm(normed, streams[s], _normW[s]!, _normB[s]!, _c.NormEps);
                float* src = (float*)normed.DataPointer;
                for (int t = 0; t < seq; t++)
                    Buffer.MemoryCopy(src + (long)t * hidden, dst + (long)t * perToken + (long)s * hidden, rowBytes, rowBytes);
            }
            scratch.Free(normed);

            Tensor fc1 = scratch.Add(new Tensor(new TensorShape(1, numMerged, mergedDim), DType.F32));
            backend.Linear(fc1, grouped, _fc1W!, _fc1B);
            scratch.Free(grouped);
            Tensor act = scratch.Add(new Tensor(new TensorShape(1, numMerged, mergedDim), DType.F32));
            if (_c.MergerExactGelu)
                backend.GeluErf(act, fc1);
            else
                backend.Gelu(act, fc1);
            scratch.Free(fc1);
            Tensor proj = scratch.Add(new Tensor(new TensorShape(1, numMerged, _c.OutHiddenSize), DType.F32));
            backend.Linear(proj, act, _fc2W!, _fc2B);
            scratch.Free(act);

            Tensor outp = scratch.Add(new Tensor(new TensorShape(numMerged, _c.OutHiddenSize), DType.F32));
            long bytes = (long)numMerged * _c.OutHiddenSize * sizeof(float);
            Buffer.MemoryCopy((void*)proj.DataPointer, (void*)outp.DataPointer, bytes, bytes);
            scratch.Free(proj);
            return scratch.Keep(outp);
        }
    }

    private sealed unsafe class Merger
    {
        private readonly Qwen3VlVisionConfig _c;
        private readonly bool _postShuffle;
        private readonly int _mergedDim;
        private Tensor? _normW, _normB, _fc1W, _fc1B, _fc2W, _fc2B;

        public Merger(Qwen3VlVisionConfig c, bool postShuffleNorm)
        {
            _c = c;
            _postShuffle = postShuffleNorm;
            _mergedDim = c.HiddenSize * c.SpatialMergeSize * c.SpatialMergeSize;
        }

        public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string p)
        {
            _normW = TensorCasts.EnsureF32(w[$"{p}.norm.weight"]); _normB = TensorCasts.EnsureF32(w[$"{p}.norm.bias"]);
            _fc1W = w[$"{p}.linear_fc1.weight"]; _fc1B = w[$"{p}.linear_fc1.bias"];
            _fc2W = w[$"{p}.linear_fc2.weight"]; _fc2B = w[$"{p}.linear_fc2.bias"];
        }

        public IEnumerable<Tensor> EnumerateWeights()
        {
            foreach (Tensor? t in new[] { _normW, _normB, _fc1W, _fc1B, _fc2W, _fc2B })
                if (t is not null) yield return t;
        }

        /// <summary>Merges <c>spatial_merge²</c> consecutive patch tokens → one <c>OutHiddenSize</c> token.</summary>
        public Tensor Forward(IBackend backend, Tensor hidden3d, int seq, int merge)
        {
            int H = _c.HiddenSize;
            int numMerged = seq / (merge * merge);

            using Scratch scratch = new();
            Tensor grouped;
            if (_postShuffle)
            {
                // group first, then LayerNorm over the merged dim.
                Tensor g = scratch.Add(GroupBlocks(hidden3d, seq, H, numMerged));
                Tensor normed = scratch.Add(new Tensor(new TensorShape(1, numMerged, _mergedDim), DType.F32));
                backend.LayerNorm(normed, g, _normW!, _normB!, 1e-6f);
                scratch.Free(g);
                grouped = normed;
            }
            else
            {
                // LayerNorm over hidden per patch, then group.
                Tensor normed = scratch.Add(new Tensor(new TensorShape(1, seq, H), DType.F32));
                backend.LayerNorm(normed, hidden3d, _normW!, _normB!, 1e-6f);
                grouped = scratch.Add(GroupBlocks(normed, seq, H, numMerged));
                scratch.Free(normed);
            }

            Tensor fc1 = scratch.Add(new Tensor(new TensorShape(1, numMerged, _mergedDim), DType.F32));
            backend.Linear(fc1, grouped, _fc1W!, _fc1B);
            scratch.Free(grouped);
            Tensor act = scratch.Add(new Tensor(new TensorShape(1, numMerged, _mergedDim), DType.F32));
            if (_c.MergerExactGelu)
                backend.GeluErf(act, fc1);
            else
                backend.Gelu(act, fc1);
            scratch.Free(fc1);
            Tensor outp = scratch.Add(new Tensor(new TensorShape(numMerged, _c.OutHiddenSize), DType.F32));
            Tensor outp3d = scratch.Add(new Tensor(new TensorShape(1, numMerged, _c.OutHiddenSize), DType.F32));
            backend.Linear(outp3d, act, _fc2W!, _fc2B);
            scratch.Free(act);
            long bytes = (long)numMerged * _c.OutHiddenSize * sizeof(float);
            Buffer.MemoryCopy((void*)outp3d.DataPointer, (void*)outp.DataPointer, bytes, bytes);
            scratch.Free(outp3d);
            return scratch.Keep(outp);
        }

        private static Tensor GroupBlocks(Tensor hidden3d, int seq, int H, int numMerged)
        {
            int blockSize = seq / numMerged; // = merge²
            int mergedDim = H * blockSize;
            Tensor outp = new Tensor(new TensorShape(1, numMerged, mergedDim), DType.F32);
            try
            {
                // consecutive blockSize patch tokens are one 2×2 block (merge-block order) → concat their hidden dims.
                long bytes = (long)mergedDim * sizeof(float);
                Buffer.MemoryCopy((void*)hidden3d.DataPointer, (void*)outp.DataPointer, (long)numMerged * bytes, (long)numMerged * bytes);
                return outp;
            }
            catch
            {
                outp.Dispose();
                throw;
            }
        }
    }
}
