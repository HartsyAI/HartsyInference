using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Streaming;

namespace HartsyInference.Diffusion.Models.Vae;

/// <summary>Causal 3D convolution (Wan2.2 / video-VAE family), ported from <c>CausalConv3d(nn.Conv3d)</c> in upstream <c>vae2_2.py</c>. Reusable by any 3D causal VAE (Wan, LTX, future video models).
///
/// <para><b>Design:</b> decomposed into existing <see cref="IBackend.Conv2D"/> calls over the temporal kernel taps, so it runs on EVERY backend (CPU/CUDA/Vulkan) with no new kernel — <c>out[t] = Σ_dt Conv2D(paddedInput[t·strideT + dt], weight[:,:,dt])</c>. Spatial padding is symmetric; temporal padding is <b>causal</b> (left-only, <c>2·padT</c> frames) so a frame never sees the future. An optional <paramref name="cacheFrames"/> prepend supports chunked/streaming decode (the caller owns the cache; <c>CACHE_T=2</c> for Wan2.2).</para>
///
/// <para>Operates on 5-D tensors <c>[B, C, T, H, W]</c>. Bias is added once after the temporal sum.</para></summary>
public sealed unsafe class CausalConv3d : IVaeModule
{
    /// <summary>Test-only escape hatch: forces the original per-frame accumulate loop instead of the batched fast path,
    /// so a parity test can prove the two produce identical output. Never set in production.</summary>
    public static bool DisableBatchedPath;

    /// <summary>Test-only escape hatch: skips the backend's native 3-D convolution so the batched path runs its per-tap
    /// 2-D decomposition, letting a parity test compare the two on one backend. Never set in production.</summary>
    public static bool DisableNativeConv3d;

    private readonly int _cOut;
    private readonly int _cIn;
    private readonly int _kt;
    private readonly int _kh;
    private readonly int _kw;
    private readonly int _strideT;
    private readonly int _strideH;
    private readonly int _strideW;
    private readonly int _padH;
    private readonly int _padW;
    private readonly int _padTLeft;   // causal: 2 * padT frames on the left only; non-causal: padT on the left
    private readonly int _padTRight;  // non-causal: padT frames on the right (replicate last frame)
    private readonly bool _causal;
    private readonly bool _replicateFirstPad;   // LTX/HunyuanVideo: pad with copies of the edge frame instead of zeros
    private readonly bool _spatialReplicatePad; // HunyuanVideo: F.pad(mode="replicate") spatially instead of zero-pad
    private readonly bool _spatialReflectPad;   // LTX-2: F.pad(mode="reflect") spatially instead of zero-pad
    // The two weight forms are not held together for long. The per-tap slices are cut the first time a call needs them, and a
    // conv the backend's native 3-D op has declined DeclinesBeforeSettling times without ever serving lets go of the 5-D form:
    // a conv that runs per tap would otherwise keep a second copy of its weights on the host and, on a device backend that
    // promotes weights it uses, on the device (a decoder of 528M parameters held 2 GB for 1 GB of weights). One decline is not
    // enough to settle, because a native call also declines when it runs out of workspace for one geometry.
    private const int DeclinesBeforeSettling = 2;
    private readonly object _weightGate = new();
    private Tensor? _weight5d;      // [cOut, cIn, kt, kh, kw] in the compute dtype — what a native 3-D conv reads; null once declined
    private Tensor[]? _weight2d;    // kt slices of [cOut, cIn, kh, kw] — the per-tap path; null until a call needs it
    private bool _nativeServed;     // the backend's native 3-D conv has run this conv at least once
    private int _nativeDeclines;    // calls it declined, counted while it has never served the conv
    private bool _nativeDeclined;   // it declined DeclinesBeforeSettling times and never served: the 5-D form is gone
    private readonly Tensor? _bias;         // F32 in every compute dtype: a BF16 output rounds the sum once
    private readonly Tensor _zero;          // one zero in the compute dtype, broadcast when there is no bias
    private readonly DType _computeDtype; // activation + conv-weight dtype (F32 default; BF16 = SeedVR2 memory mode, batched path only)

    /// <summary>Builds the op from a 5-D conv weight <c>[cOut, cIn, kt, kh, kw]</c> and optional bias, pre-slicing the kt temporal taps into 2-D conv weights. <paramref name="padT"/>/<paramref name="padH"/>/<paramref name="padW"/> are the nn.Conv3d <c>padding</c> values (temporal becomes <c>2·padT</c> causal-left). <paramref name="replicateFirstPad"/> fills the leading causal frames with copies of the input's first frame (LTX-Video, HunyuanVideo) instead of zeros (Wan2.2). <paramref name="spatialReplicatePad"/> pads H/W borders by edge replication (HunyuanVideo <c>F.pad(mode="replicate")</c>) instead of zeros. <paramref name="spatialReflectPad"/> pads H/W borders by mirror-reflection (LTX-2 <c>F.pad(mode="reflect")</c>) instead of zeros — mutually exclusive with <paramref name="spatialReplicatePad"/>, and only supported on the batch-1 fast path.</summary>
    public CausalConv3d(Tensor weight5d, Tensor? bias, int strideT = 1, int strideH = 1, int strideW = 1, int padT = 0,
        int padH = 0, int padW = 0, bool replicateFirstPad = false, bool causal = true,
        bool spatialReplicatePad = false, bool spatialReflectPad = false, DType? computeDtype = null)
    {
        _computeDtype = computeDtype ?? DType.F32;
        if (_computeDtype != DType.F32 && _computeDtype != DType.BF16)
            throw new ArgumentException($"CausalConv3d computeDtype supports F32 or BF16, got {_computeDtype}.", nameof(computeDtype));
        _replicateFirstPad = replicateFirstPad;
        _spatialReplicatePad = spatialReplicatePad;
        _spatialReflectPad = spatialReflectPad;
        _causal = causal;
        if (weight5d.Shape.Rank != 5)
            throw new ArgumentException($"weight must be 5-D [cOut,cIn,kt,kh,kw], got {weight5d.Shape}.", nameof(weight5d));
        _cOut = (int)weight5d.Shape[0];
        _cIn = (int)weight5d.Shape[1];
        _kt = (int)weight5d.Shape[2];
        _kh = (int)weight5d.Shape[3];
        _kw = (int)weight5d.Shape[4];
        _strideT = strideT; _strideH = strideH; _strideW = strideW;
        _padH = padH; _padW = padW;
        _padTLeft = causal ? 2 * padT : padT;     // non-causal splits the temporal pad symmetrically
        _padTRight = causal ? 0 : padT;
        // An owned copy in every case: the layer's tensors are its own, so Dispose can release them without touching the loader's.
        // A copy made before a later one fails is released here: the constructor never returns, so no Dispose can reach it.
        Tensor? ownedBias = null, zero = null;
        try
        {
            ownedBias = bias?.CastTo(DType.F32);
            zero = new Tensor(new TensorShape(1), _computeDtype);
            zero.AsSpan<byte>().Clear();
            _weight5d = weight5d.CastTo(_computeDtype);   // an owned copy either way
        }
        catch
        {
            ownedBias?.Dispose();
            zero?.Dispose();
            throw;
        }
        _bias = ownedBias;
        _zero = zero;
    }

    /// <summary>Output channel count.</summary>
    public int OutChannels => _cOut;

    /// <summary>Number of temporal padding frames (causal, left). With a streaming cache of this many frames, no zero-padding is needed after the first chunk.</summary>
    public int TemporalPad => _padTLeft;

    /// <summary>Pre-slices a contiguous <c>[cOut,cIn,kt,kh,kw]</c> weight into kt tensors of <c>[cOut,cIn,kh,kw]</c>.</summary>
    private Tensor[] SliceTemporal(Tensor weight5d)
    {
        // The cast temporary must stay reachable for the whole copy loop: `sp` is a raw pointer, so once the local
        // is dead the GC can finalize the Tensor mid-loop and free the buffer under us (AccessViolation under
        // memory pressure). The Dispose at the end doubles as the keep-alive AND fixes the leak (the
        // full VAE's cast slices are ~240 MB otherwise held until GC).
        using Tensor? cast = weight5d.DType == DType.F32 ? null : weight5d.CastTo(DType.F32);
        Tensor src = cast ?? weight5d;
        float* sp = (float*)src.DataPointer;
        int khw = _kh * _kw;
        Tensor[] slices = new Tensor[_kt];
        try
        {
            for (int dt = 0; dt < _kt; dt++)
            {
                Tensor w = new Tensor(new TensorShape(_cOut, _cIn, _kh, _kw), DType.F32);
                slices[dt] = w;
                float* dp = (float*)w.DataPointer;
                for (int co = 0; co < _cOut; co++)
                    for (int ci = 0; ci < _cIn; ci++)
                    {
                        long srcOff = (((long)co * _cIn + ci) * _kt + dt) * khw;
                        long dstOff = ((long)co * _cIn + ci) * khw;
                        Buffer.MemoryCopy(sp + srcOff, dp + dstOff, (long)khw * 4, (long)khw * 4);
                    }
                if (_computeDtype != DType.F32)
                {
                    slices[dt] = w.CastTo(_computeDtype);
                    w.Dispose();
                }
            }
        }
        catch
        {
            foreach (Tensor? slice in slices) slice?.Dispose();
            throw;
        }
        GC.KeepAlive(weight5d);
        return slices;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_weightGate)
        {
            _weight5d?.Dispose();
            _weight5d = null;
            if (_weight2d is not null)
                foreach (Tensor slice in _weight2d) slice.Dispose();
            _weight2d = null;
        }
        _bias?.Dispose();
        _zero.Dispose();
    }

    /// <summary>Enumerates the weight forms the conv holds now and the bias, for GPU preloading and release: the 5-D weight
    /// before the first call, then whichever form the first calls settle on (the per-tap slices once a native 3-D conv has
    /// declined, the 5-D weight while it serves). Enumerate again after the first forward rather than keeping the list.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor? weight5d;
        Tensor[]? weight2d;
        lock (_weightGate)
        {
            weight5d = _weight5d;
            weight2d = _weight2d;
        }

        if (weight5d is not null) yield return weight5d;
        if (weight2d is not null)
        {
            foreach (Tensor w in weight2d) yield return w;
        }

        if (_bias is not null) yield return _bias;
    }

    /// <summary>The per-tap slices, cut from the 5-D weight on first use.</summary>
    private Tensor[] Slices()
    {
        lock (_weightGate)
        {
            return _weight2d ??= SliceTemporal(_weight5d ?? throw new InvalidOperationException("The conv holds no weights."));
        }
    }

    /// <summary>The backend's native 3-D conv has declined a conv repeatedly and never served it: release the 5-D form, on the
    /// host and on the device, since nothing reads it again. The slices are not preloaded here: a backend that
    /// promotes the weights a conv keeps using does so, and one that does not is left to its own budget.</summary>
    private void SettleOnPerTap(IBackend backend)
    {
        Tensor? old;
        lock (_weightGate)
        {
            if (_nativeDeclined)
                return;
            _nativeDeclined = true;
            _weight2d ??= SliceTemporal(_weight5d ?? throw new InvalidOperationException("The conv holds no weights."));
            old = _weight5d;
            _weight5d = null;
        }

        if (old is not null)
        {
            backend.FreeWeights([old]);
            old.Dispose();
        }
    }

    /// <summary>Runs the causal 3D conv. <paramref name="input"/> is <c>[B, cIn, Tin, H, W]</c>; <paramref name="cacheFrames"/> (optional <c>[B, cIn, C, H, W]</c>) prepends streaming context, replacing that many zero-pad frames. Returns <c>[B, cOut, Tout, H', W']</c>.
    /// <para><paramref name="padTLeftOverride"/> replaces the constructed left temporal pad for this call. A strided
    /// streaming caller that supplies its own left context by CONCATENATION needs 0 here: the stride grid is anchored
    /// at the start of the padded input, so leaving the pad in place shifts every window and silently mis-phases the
    /// output rather than failing.</para></summary>
    public Tensor Forward(IBackend backend, Tensor input, Tensor? cacheFrames = null, int? padTLeftOverride = null)
    {
        if (input.DType != _computeDtype)
            throw new ArgumentException($"CausalConv3d compute dtype is {_computeDtype} but input is {input.DType}.", nameof(input));
        int batch = (int)input.Shape[0];
        int tin = (int)input.Shape[2];
        int h = (int)input.Shape[3];
        int w = (int)input.Shape[4];
        int cacheLen = cacheFrames is null ? 0 : (int)cacheFrames.Shape[2];

        int padTLeft = padTLeftOverride ?? _padTLeft;
        int paddedT = padTLeft + tin + _padTRight;               // cache occupies first cacheLen of the left pad
        int tout = (paddedT - _kt) / _strideT + 1;
        if (tout < 1)
            throw new ArgumentException($"CausalConv3d produced Tout={tout} (Tin={tin}, kt={_kt}, padTLeft={padTLeft}).");
        int hOut = (h + 2 * _padH - _kh) / _strideH + 1;
        int wOut = (w + 2 * _padW - _kw) / _strideW + 1;
        int zeroPad = padTLeft - cacheLen;                       // leading all-zero frames

        // FAST PATH — batched convolution (B=1: every video-VAE decode). The per-frame loop below fires tout·kt tiny
        // Conv2D+glue ops per layer (plus HOST replicate-pad loops on the HunyuanVideo/LTX path), leaving the GPU
        // idle ~66% on host dispatch. Instead build the frame-major padded input ONCE (temporal zero/replicate pad +
        // spatial edge-replicate baked in), run kt batched Conv2D calls over ALL frames, then a strided tap accumulate —
        // ~(2+2·kt) ops instead of tout·kt·4. Zero-pad frames convolve to 0 (no bias in the per-tap Conv2D),
        // matching the per-frame skip; replicate-pad frames contribute exactly like F.pad(mode="replicate").
        if (batch == 1 && !DisableBatchedPath)
        {
            // Both spatial pad modes are folded into BuildPaddedFrames' single pass — a separate host pad here
            // would D2H-drain the whole activation and re-upload it between every conv.
            bool reflectPre = _spatialReflectPad && (_padH > 0 || _padW > 0);
            bool spatialPre = !reflectPre && _spatialReplicatePad && (_padH > 0 || _padW > 0);
            bool prePad = reflectPre || spatialPre;
            int convPadH = prePad ? 0 : _padH;
            int convPadW = prePad ? 0 : _padW;
            // `padded`'s allocated size must match what BuildPaddedFrames' kernel actually writes: when the kernel
            // pads INTERNALLY (padH=_padH passed below), hp/wp must include that padding, or the kernel's Hp/Wp
            // (H+2*padH) exceeds the buffer it writes into — confirmed via compute-sanitizer memcheck as an
            // out-of-bounds write in wan_vae_build_padded (2026-07-23), the root cause of the CausalConv3d
            // batched-path e2e crash on HunyuanVideo/Kandinsky5's replicate-pad VAE convs.
            int hp = prePad ? h + 2 * _padH : h;
            int wp = prePad ? w + 2 * _padW : w;
            using Tensor padded = new Tensor(new TensorShape(paddedT, _cIn, hp, wp), _computeDtype);
            backend.BuildPaddedFrames(padded, input, cacheFrames, zeroPad, _replicateFirstPad,
                prePad ? _padH : 0, prePad ? _padW : 0, reflectPre);
            Tensor fastOut = new Tensor(new TensorShape([1L, _cOut, tout, hOut, wOut]), _computeDtype);
            try
            {
                ConvolveFrames(backend, fastOut, padded, convPadH, convPadW);
                return fastOut;
            }
            catch
            {
                fastOut.Dispose();
                throw;
            }
        }

        // Device-resident output: every temporal slot is written by the strided frame scatter below (GPU), so no host clear.
        if (_computeDtype != DType.F32)
            throw new NotSupportedException("CausalConv3d BF16 compute supports only the batched B=1 fast path.");
        Tensor[] perTap = Slices();
        Tensor output = new Tensor(new TensorShape([(long)batch, _cOut, tout, hOut, wOut]), DType.F32);
        Span<long> slotDims = [batch, _cOut, 1, hOut, wOut];
        StridedView biasView = StridedView.VectorAlong(slotDims, 1);

        for (int to = 0; to < tout; to++)
        {
            Tensor? acc = null;
            for (int dt = 0; dt < _kt; dt++)
            {
                int srcT = to * _strideT + dt;
                Tensor? frame = ResolveFrame(backend, srcT, zeroPad, cacheLen, cacheFrames, input, batch, h, w);
                if (frame is null) continue;                    // zero-pad frame contributes nothing
                if (_spatialReplicatePad && (_padH > 0 || _padW > 0))
                {
                    Tensor padded = ReplicatePadSpatial(backend, frame, batch, h, w);
                    frame.Dispose();
                    frame = padded;
                }
                Tensor conv = new Tensor(new TensorShape(batch, _cOut, hOut, wOut), DType.F32);
                backend.Conv2D(conv, frame, perTap[dt], null, _strideH, _strideW,
                    _spatialReplicatePad ? 0 : _padH, _spatialReplicatePad ? 0 : _padW);
                frame.Dispose();
                if (acc is null) { acc = conv; }
                else { backend.Add(acc, acc, conv); conv.Dispose(); }   // taps must accumulate on-GPU: a host add is a D2H per tap
            }

            // Write the accumulated frame into output[:, :, to] on the device and add the bias in place; a host write goes
            // stale vs the device copy.
            if (acc is null)
            {
                acc = new Tensor(new TensorShape(batch, _cOut, hOut, wOut), DType.F32);
                new Span<float>((float*)acc.DataPointer, checked((int)acc.Shape.ElementCount)).Clear();
            }
            StridedView slot = StridedView.Of(output.Shape).Slice(2, to, 1);
            backend.CopyStrided(output, acc, StridedCopySpec.Scatter(slot));
            if (_bias is not null) backend.AccumulateStrided(output, _bias, new StridedCopySpec(slot, biasView));
            acc.Dispose();
        }
        return output;
    }

    // The batched path's convolution of the padded frames [paddedT, cIn, H, W] into output [1, cOut, Tout, H', W'].
    private void ConvolveFrames(IBackend backend, Tensor output, Tensor padded, int convPadH, int convPadW)
    {
        int paddedT = (int)padded.Shape[0], tout = (int)output.Shape[2], hOut = (int)output.Shape[3], wOut = (int)output.Shape[4];
        // Native 3-D convolution where the backend has one: every tap in one reduction, and only the output frames
        // are computed — the per-tap pass below convolves all paddedT frames for each of the kt taps.
        bool tryNative = !DisableNativeConv3d && !_nativeDeclined;
        if (tryNative && backend.TryConv3DFrameMajor(output, padded, _weight5d!, _bias, _strideT, _strideH, _strideW, convPadH, convPadW))
        {
            _nativeServed = true;
            return;
        }

        Tensor[] weights2d = Slices();
        if (tryNative && !_nativeServed && ++_nativeDeclines >= DeclinesBeforeSettling)
            SettleOnPerTap(backend);
        FillBias(backend, output);
        // Each tap's frame-major conv output [paddedT, cOut, H', W'] adds its strideT-spaced frames into the
        // channel-major output: out[co, to] += convDt[to·strideT + dt, co].
        StridedView taps = StridedView.Of(output.Shape).Select(0, 0).Permute([1, 0, 2, 3]);
        for (int dt = 0; dt < _kt; dt++)
        {
            using Tensor convDt = new Tensor(new TensorShape(paddedT, _cOut, hOut, wOut), _computeDtype);
            backend.Conv2D(convDt, padded, weights2d[dt], null, _strideH, _strideW, convPadH, convPadW);
            backend.AccumulateStrided(output, convDt, new StridedCopySpec(taps, StridedView.Of(convDt.Shape).Slice(0, dt, tout, _strideT)));
        }
    }

    /// <summary><see cref="Forward"/> for one chunk of a stream. The left context is the tail of the input the conv saw on
    /// earlier chunks, kept in <paramref name="cache"/>; while the stream is shorter than the context, the missing frames are filled
    /// the way a whole-clip pass pads them: the oldest frame repeated for a replicate-padded conv, zeros for a zero-padded one. The
    /// chunk's own tail is staged for the next call. A null cache, or a conv with no temporal context, is a plain <see cref="Forward"/>.</summary>
    /// <exception cref="InvalidOperationException">The conv is not causal: its output would depend on frames after the chunk.</exception>
    public Tensor ForwardStreaming(IBackend backend, Tensor input, CausalStreamCache? cache)
    {
        if (cache is null || _padTLeft == 0)
            return Forward(backend, input);
        if (!_causal)
            throw new InvalidOperationException("Only a causal convolution can run a stream a chunk at a time.");
        FrameTailCache tail = cache.NextTail(_padTLeft);
        // The complete tail is already in convolution order. Forward only reads it and
        // finishes using it before AdvanceTail can retire it. Only a short tail needs a copy.
        using Tensor? replicated = _replicateFirstPad && tail.HeldFrames < _padTLeft ? tail.ReplicatePadded(_padTLeft) : null;
        // Forward zero-fills whatever a short context leaves of the left pad.
        Tensor output = Forward(backend, input, replicated ?? tail.Current);
        try
        {
            cache.AdvanceTail(tail, input);
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }

    /// <summary>Extracts temporal frame <paramref name="srcT"/> of the (conceptually) left-padded input as a <c>[B, cIn, H, W]</c> tensor, or null for an all-zero pad frame.</summary>
    private Tensor? ResolveFrame(IBackend backend, int srcT, int zeroPad, int cacheLen, Tensor? cache, Tensor input, int batch, int h, int w)
    {
        long frame = (long)h * w;
        Tensor outF = new Tensor(new TensorShape(batch, _cIn, h, w), DType.F32);
        if (srcT < zeroPad)                                     // leading causal-pad frame
        {
            if (!_replicateFirstPad) { outF.Dispose(); return null; }   // zero (Wan): no contribution
            StridedCopies.SliceAxis(backend, outF, input, 2, 0, 1);     // LTX: replicate the input's first frame
            return outF;
        }
        int afterZero = srcT - zeroPad;
        if (afterZero < cacheLen)                               // cache frame → device strided extract
        {
            StridedCopies.SliceAxis(backend, outF, cache!, 2, afterZero, 1);
        }
        else                                                    // real input frame (or trailing edge-replicate)
        {
            int ti = afterZero - cacheLen;
            int tin = (int)input.Shape[2];
            if (ti >= tin) ti = tin - 1;                        // non-causal trailing pad: replicate the last frame
            StridedCopies.SliceAxis(backend, outF, input, 2, ti, 1);
        }
        return outF;
    }

    /// <summary>Edge-replicate pads a <c>[B, cIn, H, W]</c> frame to <c>[B, cIn, H+2·padH, W+2·padW]</c> (HunyuanVideo <c>F.pad(mode="replicate")</c>).</summary>
    private Tensor ReplicatePadSpatial(IBackend backend, Tensor frame, int batch, int h, int w)
    {
        Tensor outF = new Tensor(new TensorShape(batch, _cIn, h + 2 * _padH, w + 2 * _padW), DType.F32);
        backend.Pad(outF, frame, new PadSpec(PadMode.Replicate, [0, 0, _padH, _padW], [0, 0, _padH, _padW]));
        return outF;
    }

    /// <summary>Starts the batched conv output as its per-channel bias (or zero) broadcast over every position, on the device.</summary>
    private void FillBias(IBackend backend, Tensor fastOut)
    {
        Span<long> dims = stackalloc long[5];
        fastOut.Shape.CopyDimsTo(dims);
        if (_bias is null)
        {
            backend.CopyStrided(fastOut, _zero, StridedCopySpec.Gather(new StridedView(dims, stackalloc long[5])));
            return;
        }
        if (_computeDtype == DType.F32)
        {
            backend.CopyStrided(fastOut, _bias, StridedCopySpec.Gather(StridedView.VectorAlong(dims, 1)));
            return;
        }
        // A BF16 output starts from zero and adds the F32 bias, so the bias is rounded once, not cast first.
        backend.CopyStrided(fastOut, _zero, StridedCopySpec.Gather(new StridedView(dims, stackalloc long[5])));
        backend.AccumulateStrided(fastOut, _bias, StridedCopySpec.Gather(StridedView.VectorAlong(dims, 1)));
    }


}
