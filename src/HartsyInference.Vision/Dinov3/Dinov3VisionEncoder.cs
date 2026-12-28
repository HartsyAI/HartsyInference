using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.CrossFrame;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.Dinov3;

/// <summary>DINOv3 ViT backbone with rotary patch positions. Produces <c>[B, 1 + storage + patches, hidden]</c> in the
/// reference order (CLS, storage tokens, patch tokens) after the final LayerNorm applied to every token. Patch tokens
/// get RoPE inside attention; CLS and storage tokens are not rotated and carry no position embedding.
/// <para>Load a checkpoint with <see cref="LoadWeights"/> from the HF DINOv3 layout (<c>embeddings.*</c>, <c>layer.N.*</c>,
/// <c>norm.*</c>), using a preset from <see cref="Dinov2Preset.FromDinov3Weights"/>. F32 weights are borrowed (the loader owns them); a 16-bit
/// tensor is widened into a copy the encoder owns and frees on the next load or <see cref="Dispose"/>. Input is ImageNet-normalized pixels from
/// <see cref="Dinov2ImagePreprocessor"/>.</para></summary>
public sealed class Dinov3VisionEncoder : IDinoVisionEncoder
{
    internal const string Family = "DINOv3";
    private const int HeadDim = 64;

    private readonly Dinov2Preset _preset;
    private readonly Dinov3Layer[] _layers;

    private Tensor? _patchW, _patchB;   // [hidden,3,p,p], [hidden]
    private Tensor? _clsToken;          // [1,1,hidden]
    private Tensor? _storageTokens;     // [1,storage,hidden]
    private Tensor? _finalLnW, _finalLnB;
    private readonly List<Tensor> _owned = [];   // the F32 copies made at load
    private bool _loaded, _disposed;

    /// <param name="attention">The precision the attention may run in; <see cref="Dinov3AttentionPrecision.Exact"/> keeps F32.</param>
    public Dinov3VisionEncoder(Dinov2Preset preset, Dinov3AttentionPrecision attention = Dinov3AttentionPrecision.Exact)
    {
        ArgumentNullException.ThrowIfNull(preset);
        if (!preset.UsesRotaryPositionEmbedding)
            throw new ArgumentException("Dinov3VisionEncoder takes a DINOv3 (RoPE) preset; use Dinov2VisionEncoder for DINOv2.", nameof(preset));
        if (preset.HiddenSize % preset.NumHeads != 0 || preset.HiddenSize / preset.NumHeads != HeadDim)
            throw new ArgumentException($"DINOv3 heads are {HeadDim} wide; got hidden {preset.HiddenSize} over {preset.NumHeads} heads.", nameof(preset));
        _preset = preset;
        _layers = new Dinov3Layer[preset.NumLayers];
        for (int i = 0; i < preset.NumLayers; i++)
            _layers[i] = new Dinov3Layer(preset.HiddenSize, preset.NumHeads, preset.IntermediateSize, preset.LayerNormEps, preset.GatedMlp, preset.AttentionQkvBias, attention);
    }

    public Dinov2Preset Preset => _preset;

    /// <summary>The rope periods the checkpoint stores (<c>headDim/4</c> values), used in place of the computed ones; null for the computed ones. Kept across loads.</summary>
    public float[]? RopePeriods { get; set; }
    public int HiddenSize => _preset.HiddenSize;

    /// <summary>Tokens per image at <see cref="Dinov2Preset.ImageSize"/>: CLS, storage tokens and patches.</summary>
    public int SequenceLength => 1 + _preset.NumRegisterTokens + _preset.NumPatches;

    /// <summary>Loads the HF-layout DINOv3 tensors under <paramref name="prefix"/>; shapes are checked against the preset. Free the previous
    /// weights from a device first. A load that throws leaves the encoder without weights.</summary>
    /// <exception cref="KeyNotFoundException">The checkpoint lacks a tensor the preset needs.</exception>
    /// <exception cref="InvalidDataException">A tensor has another shape than the preset's.</exception>
    /// <exception cref="NotSupportedException">The checkpoint's MLP or attention bias does not match the preset, or a 16-bit tensor is quantized.
    /// </exception>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(weights);
        ReleaseWeights();
        string p = prefix.Length == 0 ? "" : prefix + ".";
        int hidden = _preset.HiddenSize, storage = _preset.NumRegisterTokens;
        Tensor Take(string key, params long[] shape) => CheckpointTensors.RequireF32(weights, Family, p + key, _owned, shape);
        try
        {
            _patchW = Take("embeddings.patch_embeddings.weight", hidden, 3, _preset.PatchSize, _preset.PatchSize);
            _patchB = Take("embeddings.patch_embeddings.bias", hidden);
            _clsToken = Take("embeddings.cls_token", 1, 1, hidden);
            _storageTokens = Take("embeddings.register_tokens", 1, storage, hidden);
            for (int i = 0; i < _layers.Length; i++) _layers[i].LoadWeights(weights, $"{p}layer.{i}", _owned);
            if (_preset.HasFinalNorm)
            {
                _finalLnW = Take("norm.weight", hidden);
                _finalLnB = Take("norm.bias", hidden);
            }

            _loaded = true;
        }
        catch
        {
            ReleaseWeights();
            throw;
        }
    }

    /// <summary>Frees the copies the encoder made at load; borrowed tensors stay with their owner. Free the weights from a device first.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ReleaseWeights();
    }

    private void ReleaseWeights()
    {
        _loaded = false;
        _patchW = _patchB = _clsToken = _storageTokens = _finalLnW = _finalLnB = null;
        foreach (Dinov3Layer layer in _layers) layer.ReleaseWeights();
        foreach (Tensor copy in _owned) copy.Dispose();
        _owned.Clear();
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] head = [_patchW, _patchB, _clsToken, _storageTokens, _finalLnW, _finalLnB];
        foreach (Tensor? t in head) if (t is not null) yield return t;
        foreach (Dinov3Layer l in _layers) foreach (Tensor t in l.EnumerateWeights()) yield return t;
    }

    /// <summary>Encodes pixels <c>[B,3,H,W]</c> (H and W multiples of the patch size) into <c>[B, S, hidden]</c> with the final
    /// LayerNorm applied to every token, or the last block's output as it is when the preset has no final norm
    /// (<see cref="Dinov2Preset.HasFinalNorm"/>).</summary>
    public Tensor Encode(IBackend backend, Tensor pixelValues)
    {
        Tensor h = EncodeBlocks(backend, pixelValues, _layers.Length - 1);
        if (!_preset.HasFinalNorm) return h;
        using (h)
        {
            Tensor normed = new(h.Shape, DType.F32);
            try
            {
                backend.LayerNorm(normed, h, _finalLnW!, _finalLnB!, _preset.LayerNormEps);
                return normed;
            }
            catch
            {
                normed.Dispose();
                throw;
            }
        }
    }

    /// <summary>The token sequence after blocks <c>0..lastBlock</c>, before the final norm; <paramref name="lastBlock"/> of -1
    /// returns the embeddings alone. For parity taps; the caller owns the result.</summary>
    public Tensor EncodeBlocks(IBackend backend, Tensor pixelValues, int lastBlock)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (lastBlock < -1 || lastBlock >= _layers.Length)
            throw new ArgumentOutOfRangeException(nameof(lastBlock), lastBlock, $"Last block must be -1 or below {_layers.Length}.");
        return RunBlocks(backend, pixelValues, lastBlock, tapBlocks: default, taps: null);
    }

    /// <summary>The token sequences after each block in <paramref name="blockIndices"/>, from one forward pass and before any final norm: the raw block
    /// outputs a multi-scale head (DPT-style) reads. The blocks must be distinct and in range; the result is in the order given and the caller owns every
    /// tensor. Blocks past the last one asked for are not run.</summary>
    public Tensor[] EncodeIntermediates(IBackend backend, Tensor pixelValues, ReadOnlySpan<int> blockIndices) =>
        EncodeIntermediates(backend, pixelValues, blockIndices, prefixResetBlocks: default);

    /// <summary><see cref="EncodeIntermediates(IBackend, Tensor, ReadOnlySpan{int})"/>, where the blocks in <paramref name="prefixResetBlocks"/> keep the CLS
    /// and storage tokens they were given, so only the patch tokens move on: a lone frame through Depth Pro 2's cross-frame blocks.</summary>
    /// <remarks>A <paramref name="rope"/> cache keeps the RoPE tables on the device for the next call of the same shape; without one they are built and uploaded for this call.</remarks>
    public Tensor[] EncodeIntermediates(IBackend backend, Tensor pixelValues, ReadOnlySpan<int> blockIndices, ReadOnlySpan<int> prefixResetBlocks,
        Dinov3RopeCache? rope = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        int last = CheckTaps(blockIndices, prefixResetBlocks, nameof(prefixResetBlocks));
        return CollectTaps(backend, pixelValues, last, blockIndices, prefixResetBlocks, crossFrameBlocks: default, ring: null, rope);
    }

    /// <summary>
    /// <see cref="EncodeIntermediates(IBackend, Tensor, ReadOnlySpan{int})"/> over the frames of one clip or the views of one scene,
    /// <c>[T, 3, H, W]</c>: the blocks in <paramref name="crossFrameBlocks"/> run every frame as one sequence (<see cref="CrossFrameTokens"/>),
    /// each frame keeping its prefix tokens, and the others run each frame on its own. With a <paramref name="ring"/> the input is one frame
    /// (<c>T = 1</c>) whose patches in the cross-frame blocks attend to the frames the ring holds as well (<see cref="CrossFrameKvRing"/>).
    /// A <paramref name="rope"/> cache keeps the RoPE tables for the next call of the same shape; without one they are built for this call.
    /// Taps are <c>[T, prefix + patches, hidden]</c>; the caller owns them.
    /// </summary>
    public Tensor[] EncodeFrameIntermediates(IBackend backend, Tensor frames, ReadOnlySpan<int> blockIndices, ReadOnlySpan<int> crossFrameBlocks,
        CrossFrameKvRing? ring = null, Dinov3RopeCache? rope = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(frames);
        if (ring is not null && frames.Shape.Rank == 4 && frames.Shape[0] != 1)
            throw new ArgumentException($"A cached frame runs alone; got {frames.Shape[0]} frames.", nameof(frames));
        int last = CheckTaps(blockIndices, crossFrameBlocks, nameof(crossFrameBlocks));
        return CollectTaps(backend, frames, last, blockIndices, prefixResetBlocks: default, crossFrameBlocks, ring, rope);
    }

    // The highest tapped block, after checking the taps are distinct and every block named is in range.
    private int CheckTaps(ReadOnlySpan<int> blockIndices, ReadOnlySpan<int> otherBlocks, string otherName)
    {
        if (blockIndices.IsEmpty) throw new ArgumentException("Name at least one block to tap.", nameof(blockIndices));
        int last = -1;
        for (int i = 0; i < blockIndices.Length; i++)
        {
            int block = blockIndices[i];
            if (block < 0 || block >= _layers.Length)
                throw new ArgumentOutOfRangeException(nameof(blockIndices), block, $"Tapped blocks must be in 0..{_layers.Length - 1}.");
            for (int j = 0; j < i; j++)
                if (blockIndices[j] == block) throw new ArgumentException($"Block {block} is tapped twice.", nameof(blockIndices));
            last = Math.Max(last, block);
        }
        foreach (int block in otherBlocks)
            if (block < 0 || block >= _layers.Length)
                throw new ArgumentOutOfRangeException(otherName, block, $"Blocks must be in 0..{_layers.Length - 1}.");
        return last;
    }

    private Tensor[] CollectTaps(IBackend backend, Tensor pixelValues, int last, ReadOnlySpan<int> blockIndices, ReadOnlySpan<int> prefixResetBlocks,
        ReadOnlySpan<int> crossFrameBlocks, CrossFrameKvRing? ring, Dinov3RopeCache? rope = null)
    {
        Tensor?[] taps = new Tensor?[_layers.Length];
        try
        {
            // The last block run is always tapped, so every kept tensor is in taps.
            Tensor final = RunBlocks(backend, pixelValues, last, blockIndices, taps, prefixResetBlocks, crossFrameBlocks, ring, rope);
            System.Diagnostics.Debug.Assert(ReferenceEquals(final, taps[last]), "the last block run must be a tapped block");
            Tensor[] result = new Tensor[blockIndices.Length];
            for (int i = 0; i < result.Length; i++)
            {
                result[i] = taps[blockIndices[i]]!;
                taps[blockIndices[i]] = null;   // ownership moves to the caller
            }
            return result;
        }
        finally
        {
            foreach (Tensor? t in taps) t?.Dispose();
        }
    }

    // Runs blocks 0..lastBlock. A block listed in tapBlocks has its output stored in taps[block] and is not disposed when the next block starts, so the
    // caller can keep it. Without taps the last block's output is returned for the caller to dispose; with taps it is the last tapped tensor, owned by taps.
    private Tensor RunBlocks(IBackend backend, Tensor pixelValues, int lastBlock, ReadOnlySpan<int> tapBlocks, Tensor?[]? taps,
        ReadOnlySpan<int> prefixResetBlocks = default, ReadOnlySpan<int> crossFrameBlocks = default, CrossFrameKvRing? ring = null,
        Dinov3RopeCache? rope = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_loaded) throw new InvalidOperationException("Call LoadWeights first.");
        int p = _preset.PatchSize;
        if (pixelValues.Shape.Rank != 4 || pixelValues.Shape[1] != 3 || pixelValues.Shape[2] % p != 0 || pixelValues.Shape[3] % p != 0
            || pixelValues.Shape[2] == 0 || pixelValues.Shape[3] == 0)
            throw new ArgumentException($"pixelValues must be [B,3,H,W] with H and W multiples of {p}; got {pixelValues.Shape}.", nameof(pixelValues));

        int batch = (int)pixelValues.Shape[0];
        int hidden = _preset.HiddenSize;
        int gridH = (int)pixelValues.Shape[2] / p, gridW = (int)pixelValues.Shape[3] / p;
        int numPatches = gridH * gridW;
        int prefix = 1 + _preset.NumRegisterTokens;
        int seqLen = prefix + numPatches;

        Tensor h = EmbedTokens(backend, pixelValues, batch, hidden, gridH, gridW, prefix, seqLen);
        bool hIsTap = false;
        try
        {
            // Without a caller's cache the tables live for this call.
            using Dinov3RopeCache? ownRope = rope is null ? new Dinov3RopeCache() : null;
            (Tensor cos, Tensor sin, Tensor? crossCos, Tensor? crossSin) = (rope ?? ownRope!).Get(new Dinov3RopeCache.Key(batch, prefix, gridH, gridW,
                HeadDim, _preset.RoundRopePeriodsToBf16, _preset.RopeNormalizesByLongSide,
                crossFrameBlocks.IsEmpty ? null : ring is null ? batch : 0, RopePeriods), rope is null ? null : backend);
            for (int i = 0; i <= lastBlock; i++)
            {
                Tensor previous = h;
                bool previousIsTap = hIsTap;
                h = !crossFrameBlocks.Contains(i) ? _layers[i].Forward(backend, previous, cos, sin)
                    : ring is null ? JointBlock(backend, _layers[i], previous, prefix, crossCos!, crossSin!)
                    : CachedBlock(backend, i, previous, prefix, crossCos!, crossSin!, ring);
                hIsTap = false;
                try
                {
                    if (prefixResetBlocks.Contains(i)) CrossFrameTokens.RestorePrefix(backend, h, previous, prefix);
                }
                finally
                {
                    if (!previousIsTap) previous.Dispose();
                }
                hIsTap = taps is not null && tapBlocks.Contains(i);
                if (hIsTap) taps![i] = h;
            }
            return h;
        }
        catch
        {
            // CollectTaps owns every published tap, including a previous block when the next one failed.
            if (!hIsTap) h.Dispose();
            throw;
        }
    }

    // One block over every frame as one sequence; each frame keeps the prefix it went in with.
    // A lone frame is its own joint sequence (the mean of one prefix is that prefix, and the rope table of one frame is the ordinary one), so it
    // skips Join and Split and only puts its prefix back.
    private static Tensor JointBlock(IBackend backend, Dinov3Layer layer, Tensor frames, int prefix, Tensor cos, Tensor sin)
    {
        if (frames.Shape[0] == 1)
        {
            Tensor alone = layer.Forward(backend, frames, cos, sin);
            try
            {
                CrossFrameTokens.RestorePrefix(backend, alone, frames, prefix);
                return alone;
            }
            catch
            {
                alone.Dispose();
                throw;
            }
        }

        using Tensor joint = CrossFrameTokens.Join(backend, frames, prefix);
        using Tensor output = layer.Forward(backend, joint, cos, sin);
        return CrossFrameTokens.Split(backend, output, frames, prefix);
    }

    // One block over one frame whose patches attend to [pooled-prefix keys, the ring's patch keys]; the prefix passes through unchanged.
    private Tensor CachedBlock(IBackend backend, int block, Tensor frame, int prefix, Tensor cos, Tensor sin, CrossFrameKvRing ring)
    {
        int hidden = _preset.HiddenSize, seqLen = (int)frame.Shape[1], patches = seqLen - prefix;
        Dinov3Layer layer = _layers[block];
        // The frame, its prefix and patch rows, the ring and the result are only ever read and written by backend ops, so on a GPU backend
        // the block moves no tokens through the host.
        using Tensor prefixRows = new(new TensorShape(1, prefix, hidden), DType.F32);
        using Tensor patchRows = new(new TensorShape(1, patches, hidden), DType.F32);
        StridedCopies.SliceAxis(backend, prefixRows, frame, 1, 0, prefix);
        StridedCopies.SliceAxis(backend, patchRows, frame, 1, prefix, patches);

        Tensor? qMh = null;
        Tensor keys, values;
        try
        {
            (Tensor q, Tensor k, Tensor v) = layer.ProjectAttention(backend, patchRows, cos, sin);
            using (q)
            {
                Tensor pk, pv;
                try
                {
                    using Tensor pooled = ring.UpdatePrefix(backend, block, prefixRows);
                    (Tensor pq, pk, pv) = layer.ProjectAttention(backend, pooled, null, null);
                    pq.Dispose();
                }
                catch
                {
                    k.Dispose();
                    v.Dispose();
                    throw;
                }

                ring.Update(block, k, v, pk, pv);   // the ring owns all four from here
                qMh = new(new TensorShape(1, _preset.NumHeads, patches, HeadDim), DType.F32);
                backend.Permute0213(qMh, q, patches, _preset.NumHeads, HeadDim);
            }

            // Exact-length rows take the dense attention entry, which is faster on the CPU than the cache-view entry.
            (keys, values) = ring.Read(block);
        }
        catch
        {
            qMh?.Dispose();
            throw;
        }

        AttentionLayer attention = layer.AttentionFor(backend);
        Tensor attended = attention.AttendHeadMajorOperands(backend, qMh, keys, values, default);
        Tensor flat = attention.MergeHeads(backend, attended, new TensorShape(1, patches, hidden));
        using Tensor patchOut = layer.FinishAttention(backend, patchRows, flat);

        // One op writes the whole output, so a GPU backend allocates it on the device instead of uploading a host buffer first.
        Tensor next = new(frame.Shape, DType.F32);
        try
        {
            backend.Concat(next, [prefixRows, patchOut], 1);
            return next;
        }
        catch
        {
            next.Dispose();
            throw;
        }
    }

    // Patch projection, then [CLS, storage, patches] per batch item. No position embedding is added: RoPE does that in attention. Every step is a
    // backend op or a reshape that keeps the storage, so on a GPU backend the tokens never pass through the host.
    private Tensor EmbedTokens(IBackend backend, Tensor pixelValues, int batch, int hidden, int gridH, int gridW, int prefix, int seqLen)
    {
        int p = _preset.PatchSize, numPatches = gridH * gridW;
        using Tensor patches = new(new TensorShape(batch, numPatches, hidden), DType.F32);
        Tensor patch = new(new TensorShape(batch, hidden, gridH, gridW), DType.F32);
        try
        {
            backend.Conv2D(patch, pixelValues, _patchW!, _patchB!, p, p, 0, 0);
            patch = patch.IntoShape(new TensorShape(batch, hidden, numPatches));
            backend.Transpose2D(patches, patch, hidden, numPatches);
        }
        finally
        {
            patch.Dispose();
        }

        // The prefix rows of one image, [CLS, storage], repeated for every batch item.
        using Tensor one = new(new TensorShape(1, prefix, hidden), DType.F32);
        backend.Concat(one, [_clsToken!, _storageTokens!], 1);
        using Tensor prefixRows = new(new TensorShape(batch, prefix, hidden), DType.F32);
        StridedCopies.RepeatInterleave(backend, prefixRows, one, 0, batch);

        Tensor seq = new(new TensorShape(batch, seqLen, hidden), DType.F32);
        try
        {
            backend.Concat(seq, [prefixRows, patches], 1);
            return seq;
        }
        catch
        {
            seq.Dispose();
            throw;
        }
    }
}
