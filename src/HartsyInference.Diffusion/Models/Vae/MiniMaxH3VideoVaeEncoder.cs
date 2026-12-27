using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Diagnostics;

namespace HartsyInference.Diffusion.Models.Vae;

/// <summary>MiniMax-H3 video VAE encoder — the 3D causal CNN half (<c>EncoderFCN3D</c>), paired with the ViT3D
/// <see cref="MiniMaxH3VideoVaeDecoder"/>: <c>conv_in(3→128) → 6 stages (2 residual blocks each, strided downsample on
/// the first four) → per-frame GroupNorm+SiLU → conv_out(1024→48) → quant_conv</c>, then the posterior mean is taken
/// and normalized by the stored latent statistics. Supplies the keyframe and reference latents the DiT conditions on;
/// the weights ship in the same file as the decoder and were simply never read before. Every convolution holds its own
/// copy of its weights, which <see cref="Dispose"/> releases; the GroupNorm tensors are the loader's and stay with it.</summary>
public sealed unsafe class MiniMaxH3VideoVaeEncoder : IDisposable
{
    private readonly MiniMaxH3VideoVaeConfig _config;
    private int _disposed;

    private CausalConv3d? _convIn;
    private Stage[] _stages = [];
    private Tensor? _normOutWeight, _normOutBias;
    private CausalConv3d? _convOut;
    private CausalConv3d? _quantConv;

    private sealed class ResBlock
    {
        public required Tensor Norm1Weight { get; init; }
        public required Tensor Norm1Bias { get; init; }
        public required Tensor Norm2Weight { get; init; }
        public required Tensor Norm2Bias { get; init; }
        public required CausalConv3d Conv1 { get; init; }
        public required CausalConv3d Conv2 { get; init; }
        public CausalConv3d? NinShortcut { get; init; }
    }

    private sealed class Stage
    {
        public required ResBlock[] Blocks { get; init; }
        public CausalConv3d? Downsample { get; init; }
        public int SpaceStride { get; init; }
    }

    public MiniMaxH3VideoVaeEncoder(MiniMaxH3VideoVaeConfig? config = null)
    {
        _config = config ?? new MiniMaxH3VideoVaeConfig();
    }

    public MiniMaxH3VideoVaeConfig Config => _config;

    /// <summary>Test seam: the right/bottom reflect pad applied before each spatially strided downsample. Production never sets it,
    /// so it stays <see cref="PadRightBottomReflect"/>; a test swaps in the old host loop to compare whole encodes bit for bit. The
    /// pad returns a new tensor and leaves its input to the caller.</summary>
    internal Func<IBackend, Tensor, Tensor> SpatialPad { get; init; } = PadRightBottomReflect;

    /// <summary>Loads the <c>encoder.*</c> and <c>quant_conv.*</c> tensors, which sit alongside the decoder's in the
    /// same checkpoint. Spatial padding is mirror-reflect and temporal padding is causal-zero throughout, matching the
    /// reference's <c>CausalConv3d</c>; the downsample convolutions pad spatially themselves and so take none here.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        if (!MiniMaxH3VideoVaeConfig.MatchesEncoder(weights))
        {
            throw new ArgumentException(
                "Not a MiniMax-H3 video VAE encoder: 'encoder.conv_in.weight', 'encoder.conv_out.weight' and "
                + "'quant_conv.weight' are all required.");
        }
        // Each convolution holds its own weight copies. When one fails to build, the ones built before it are not yet all
        // reachable from the fields Dispose walks (a block or stage is stored only once complete), so they are released here.
        List<CausalConv3d> built = [];
        try
        {
            LoadConvolutions(weights, built);
        }
        catch
        {
            foreach (CausalConv3d conv in built)
            {
                conv.Dispose();
            }
            _convIn = null;
            _stages = [];
            _convOut = null;
            _quantConv = null;
            throw;
        }
    }

    private void LoadConvolutions(IReadOnlyDictionary<string, Tensor> weights, List<CausalConv3d> built)
    {
        _convIn = Conv(built, weights, "encoder.conv_in", padT: 1, padH: 1, padW: 1);

        int stageCount = _config.EncoderChannelMult.Length;
        _stages = new Stage[stageCount];
        for (int i = 0; i < stageCount; i++)
        {
            ResBlock[] blocks = new ResBlock[_config.EncoderResBlocks];
            for (int j = 0; j < blocks.Length; j++)
            {
                string p = $"encoder.down.{i}.block.{j}";
                blocks[j] = new ResBlock
                {
                    Norm1Weight = Require(weights, $"{p}.norm1.weight"),
                    Norm1Bias = Require(weights, $"{p}.norm1.bias"),
                    Norm2Weight = Require(weights, $"{p}.norm2.weight"),
                    Norm2Bias = Require(weights, $"{p}.norm2.bias"),
                    Conv1 = Conv(built, weights, $"{p}.conv1", padT: 1, padH: 1, padW: 1),
                    Conv2 = Conv(built, weights, $"{p}.conv2", padT: 1, padH: 1, padW: 1),
                    NinShortcut = weights.ContainsKey($"{p}.nin_shortcut.weight")
                        ? Conv(built, weights, $"{p}.nin_shortcut", padT: 0, padH: 0, padW: 0) : null,
                };
            }
            int spaceStride = _config.EncoderSpaceDown[i], timeStride = _config.EncoderTimeDown[i];
            _stages[i] = new Stage
            {
                Blocks = blocks,
                SpaceStride = spaceStride,
                // The stage downsamples only when a stride actually reduces something; the reference gates on the
                // product, so a 1x1 stage carries no downsample weights at all.
                Downsample = spaceStride * timeStride > 1
                    ? Conv(built, weights, $"encoder.down.{i}.downsample.conv", padT: 1, padH: 0, padW: 0,
                        strideT: timeStride, strideH: spaceStride, strideW: spaceStride)
                    : null,
            };
        }

        _normOutWeight = Require(weights, "encoder.norm_out.weight");
        _normOutBias = Require(weights, "encoder.norm_out.bias");
        _convOut = Conv(built, weights, "encoder.conv_out", padT: 1, padH: 1, padW: 1);
        _quantConv = Conv(built, weights, "quant_conv", padT: 0, padH: 0, padW: 0);
    }

    /// <summary>Every encoder tensor, for GPU preloading.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        if (_convIn is not null)
        {
            foreach (Tensor t in _convIn.EnumerateWeights()) yield return t;
        }
        foreach (Stage s in _stages)
        {
            foreach (ResBlock b in s.Blocks)
            {
                yield return b.Norm1Weight;
                yield return b.Norm1Bias;
                yield return b.Norm2Weight;
                yield return b.Norm2Bias;
                foreach (Tensor t in b.Conv1.EnumerateWeights()) yield return t;
                foreach (Tensor t in b.Conv2.EnumerateWeights()) yield return t;
                if (b.NinShortcut is not null)
                {
                    foreach (Tensor t in b.NinShortcut.EnumerateWeights()) yield return t;
                }
            }
            if (s.Downsample is not null)
            {
                foreach (Tensor t in s.Downsample.EnumerateWeights()) yield return t;
            }
        }
        if (_normOutWeight is not null) yield return _normOutWeight;
        if (_normOutBias is not null) yield return _normOutBias;
        if (_convOut is not null)
        {
            foreach (Tensor t in _convOut.EnumerateWeights()) yield return t;
        }
        if (_quantConv is not null)
        {
            foreach (Tensor t in _quantConv.EnumerateWeights()) yield return t;
        }
    }

    /// <summary>Releases the convolutions' owned weight copies. The GroupNorm tensors are borrowed from the loader and
    /// are left alone. Safe to call more than once.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _convIn?.Dispose();
        foreach (Stage s in _stages)
        {
            foreach (ResBlock b in s.Blocks)
            {
                b.Conv1.Dispose();
                b.Conv2.Dispose();
                b.NinShortcut?.Dispose();
            }
            s.Downsample?.Dispose();
        }
        _convOut?.Dispose();
        _quantConv?.Dispose();
        _convIn = null;
        _stages = [];
        _convOut = null;
        _quantConv = null;
    }

    /// <summary>Encodes RGB <c>[1, 3, T, H, W]</c> in [-1, 1] to normalized latents <c>[1, 24, T', H/16, W/16]</c> —
    /// the same space the DiT denoises, so the result drops straight into a keyframe or reference block.</summary>
    /// <param name="cancel">Checked before each temporal chunk and each spatial tile.</param>
    public Tensor Encode(IBackend backend, Tensor rgb, CancellationToken cancel = default) =>
        Encode(backend, rgb, cancel, stages: null);

    private Tensor Encode(IBackend backend, Tensor rgb, CancellationToken cancel, MiniMaxH3StageClock? stages)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(rgb);
        if (rgb.Shape.Rank != 5 || rgb.Shape[0] != 1 || rgb.Shape[1] != _config.OutChannels)
        {
            throw new ArgumentException($"Expected RGB [1, {_config.OutChannels}, T, H, W]; got {rgb.Shape}.", nameof(rgb));
        }
        return EncodeNormalized(backend, NormalizePixels(rgb), cancel, stages);
    }

    /// <summary>Encodes one interleaved-RGB24 frame to <c>[1, 24, 1, H/16, W/16]</c> with the pixels taken as <c>byte / 255</c>, as the Duo codec's
    /// <c>encode_reference</c> reads them, so the ImageNet normalisation sees the same single-precision values (no [-1, 1] round trip). The caller
    /// owns the result.</summary>
    public Tensor EncodeUnitRgbFrame(IBackend backend, ReadOnlySpan<byte> rgb24, int width, int height)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentNullException.ThrowIfNull(backend);
        if (width <= 0 || height <= 0 || rgb24.Length != (long)width * height * 3)
        {
            throw new ArgumentException($"expected {(long)width * height * 3} bytes for {width}x{height}; got {rgb24.Length}.", nameof(rgb24));
        }
        Tensor normalized = new Tensor(new TensorShape([1L, 3, 1, height, width]), DType.F32);
        FillUnitRgb(normalized, rgb24, width * height, 1);
        return EncodeNormalized(backend, normalized);
    }

    /// <summary>Sample the beginning of a reference video from its first complete VAE chunk.
    /// Supply frame-major RGB24 and CPU F32 Gaussian noise in [1,C,T,H,W] for the entire encoded sequence,
    /// including positions beyond the returned prefix. One RGB frame repeats throughout the first chunk.
    /// The caller owns the F32 output, rounded through FP16 before normalization and BF16 afterwards.</summary>
    public Tensor EncodeSampledPrefix(IBackend backend, ReadOnlySpan<byte> rgb24, int width, int height,
        Tensor noise, int tokens, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(noise);
        cancel.ThrowIfCancellationRequested();
        int clip = _config.ClipLength;
        if (width <= 0 || height <= 0 || width % _config.VaeRatio != 0 || height % _config.VaeRatio != 0)
            throw new ArgumentException("Expected positive RGB dimensions divisible by the VAE ratio.");
        int frameBytes = checked(width * height * 3);
        if (rgb24.Length != frameBytes && rgb24.Length != (long)clip * frameBytes)
            throw new ArgumentException($"Expected one frame or {clip} complete RGB frames.", nameof(rgb24));
        if (tokens < 1 || tokens > _config.TokensChunkSize)
            throw new ArgumentOutOfRangeException(nameof(tokens));
        if (noise.DType != DType.F32 || noise.Shape.Rank != 5 || noise.Shape[0] != 1 || noise.Shape[1] != _config.LatentChannels
            || noise.Shape[2] < tokens || noise.Shape[3] != height / _config.VaeRatio || noise.Shape[4] != width / _config.VaeRatio)
            throw new ArgumentException("Noise must cover the requested latent prefix.", nameof(noise));
        using Tensor input = new(new TensorShape([1L, 3, clip, height, width]), DType.F32);
        FillUnitRgb(input, rgb24, width * height, clip);
        using ExactGemmScope precision = new(backend);
        using Tensor moments = AdaptiveEncode(backend, input, cancel);
        backend.Sync();
        cancel.ThrowIfCancellationRequested();
        return SamplePrefix(moments, noise, tokens);
    }

    internal Tensor SamplePrefix(Tensor moments, Tensor noise, int tokens)
    {
        int channels = _config.LatentChannels;
        int h = checked((int)moments.Shape[3]), w = checked((int)moments.Shape[4]);
        int count = checked(tokens * h * w);
        int plane = checked((int)moments.Shape[2] * h * w);
        int stride = checked((int)noise.Shape[2] * h * w);
        if (moments.Shape[1] != channels * 2 || count > plane || noise.Shape[3] != h || noise.Shape[4] != w)
            throw new InvalidDataException("Video encoder moments do not match the configured sampling geometry.");
        ReadOnlySpan<float> distribution = moments.AsReadOnlySpan<float>();
        ReadOnlySpan<float> gaussian = noise.AsReadOnlySpan<float>();
        Tensor result = new(new TensorShape([1L, channels, tokens, h, w]), DType.F32);
        try
        {
            Span<float> samples = result.AsSpan<float>();
            for (int c = 0; c < channels; c++)
            {
                for (int i = 0; i < count; i++)
                {
                    float mean = distribution[c * plane + i];
                    float logVariance = distribution[(channels + c) * plane + i];
                    float sigma = MathF.Exp(0.5f * Math.Clamp(logVariance, -30f, 20f));
                    float sample = (float)(Half)(mean + sigma * gaussian[c * stride + i]);
                    float normal = (sample - _config.LatentsMean[c]) / _config.LatentsStd[c];
                    samples[c * count + i] = BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(normal));
                }
            }
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    private void FillUnitRgb(Tensor input, ReadOnlySpan<byte> rgb24, int plane, int frames)
    {
        Span<float> normalized = input.AsSpan<float>();
        for (int c = 0; c < 3; c++)
        {
            float mean = _config.PixelMean[c], std = _config.PixelStd[c];
            for (int f = 0; f < frames; f++)
            {
                int start = rgb24.Length == plane * 3 ? 0 : f * plane * 3;
                for (int i = 0; i < plane; i++)
                {
                    normalized[(c * frames + f) * plane + i] = (rgb24[start + i * 3 + c] / 255f - mean) / std;
                }
            }
        }
    }

    /// <summary>The stack, posterior mean and latent normalisation over pixels already in the encoder's normalised space; disposes
    /// <paramref name="normalized"/>.</summary>
    private Tensor EncodeNormalized(IBackend backend, Tensor normalized, CancellationToken cancel = default,
        MiniMaxH3StageClock? stages = null)
    {
        int frames = (int)normalized.Shape[2];
        Tensor moments;
        try
        {
            stages?.Lap("video encode input");
            // A single frame still runs the full stack — the temporal strides collapse it to one token — but the
            // chunked path's clip padding would invent frames that are not there.
            moments = frames == 1
                ? LastToken(AdaptiveEncode(backend, normalized, cancel))
                : EncodeTemporal(backend, normalized, cancel, stages);
        }
        finally
        {
            normalized.Dispose();
        }
        try
        {
            return NormalizeLatents(moments);
        }
        finally
        {
            moments.Dispose();
        }
    }

    /// <summary>Encodes one interleaved-RGB24 frame to <c>[1, 24, 1, H/16, W/16]</c> — the fl2va keyframe entry point.
    /// The caller owns the result.</summary>
    public Tensor EncodeRgbFrame(IBackend backend, ReadOnlySpan<byte> rgb24, int width, int height,
        CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        if (rgb24.Length < (long)width * height * 3)
        {
            throw new ArgumentException($"expected {(long)width * height * 3} bytes; got {rgb24.Length}.", nameof(rgb24));
        }
        using Tensor rgb = new Tensor(new TensorShape([1L, 3, 1, height, width]), DType.F32);
        float* p = (float*)rgb.DataPointer;
        long plane = (long)height * width;
        for (long pix = 0; pix < plane; pix++)
        {
            for (int c = 0; c < 3; c++)
            {
                p[c * plane + pix] = rgb24[(int)(pix * 3 + c)] / 127.5f - 1f;
            }
        }
        return Encode(backend, rgb, cancel);
    }

    /// <summary>Encodes a clip frame by frame from interleaved RGB24 — the ref2va reference-video entry point.</summary>
    /// <param name="stages">Laps the encode's input preparation, each temporal chunk, the readback and the latent
    /// normalisation; null times nothing.</param>
    public Tensor EncodeRgbClip(IBackend backend, IReadOnlyList<byte[]> frames, int width, int height,
        CancellationToken cancel = default, MiniMaxH3StageClock? stages = null)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentNullException.ThrowIfNull(frames);
        if (frames.Count == 0)
        {
            throw new ArgumentException("A reference clip needs at least one frame.", nameof(frames));
        }
        using Tensor rgb = new Tensor(new TensorShape([1L, 3, frames.Count, height, width]), DType.F32);
        float* p = (float*)rgb.DataPointer;
        long plane = (long)height * width;
        for (int f = 0; f < frames.Count; f++)
        {
            ReadOnlySpan<byte> src = frames[f];
            if (src.Length < plane * 3)
            {
                throw new ArgumentException($"frame {f} has {src.Length} bytes, expected {plane * 3}.", nameof(frames));
            }
            for (long pix = 0; pix < plane; pix++)
            {
                for (int c = 0; c < 3; c++)
                {
                    p[(c * frames.Count + f) * plane + pix] = src[(int)(pix * 3 + c)] / 127.5f - 1f;
                }
            }
        }
        return Encode(backend, rgb, cancel, stages);
    }

    /// <summary>Splits the clip on the encoder's own chunk length, encoding each independently, then drops the trailing
    /// tokens the reference discards. A short tail repeats the last frame rather than zero-filling.</summary>
    private Tensor EncodeTemporal(IBackend backend, Tensor x, CancellationToken cancel,
        MiniMaxH3StageClock? stages = null)
    {
        int frames = (int)x.Shape[2], clip = _config.ClipLength;
        Tensor padded = frames % clip == 0 ? x : RepeatLastFrame(x, clip - frames % clip);
        try
        {
            int chunks = (int)padded.Shape[2] / clip;
            if (stages is not null)
            {
                int tiles = _config.DecoderTiling
                    ? _config.SplitTiles((int)x.Shape[3]).Item1.Length * _config.SplitTiles((int)x.Shape[4]).Item1.Length
                    : 1;
                stages.Note($"video encode {frames} frame(s) {x.Shape[4]}x{x.Shape[3]} as {chunks} chunk(s) of {clip}, "
                    + $"{tiles} tile(s) each");
                stages.Lap("video encode pad");
            }
            List<Tensor> encoded = new List<Tensor>(chunks);
            try
            {
                for (int i = 0; i < chunks; i++)
                {
                    cancel.ThrowIfCancellationRequested();
                    using Tensor slice = SliceFrames(padded, i * clip, clip);
                    encoded.Add(AdaptiveEncode(backend, slice, cancel));
                    stages?.Lap("video encode chunk");
                }
                using Tensor joined = ConcatFrames(encoded);
                stages?.Lap("video encode readback");
                int keep = (int)joined.Shape[2] - _config.TokenDrop;
                if (keep <= 0)
                {
                    throw new ArgumentException(
                        $"MiniMax-H3 reference clip is too short: {frames} frame(s) yield {joined.Shape[2]} token(s), "
                        + $"all of which the encoder drops.", nameof(x));
                }
                return SliceFrames(joined, 0, keep);
            }
            finally
            {
                foreach (Tensor t in encoded)
                {
                    t.Dispose();
                }
            }
        }
        finally
        {
            if (!ReferenceEquals(padded, x))
            {
                padded.Dispose();
            }
        }
    }

    private Tensor AdaptiveEncode(IBackend backend, Tensor x, CancellationToken cancel) =>
        _config.DecoderTiling ? TiledEncode(backend, x, cancel) : EncodeMoments(backend, x);

    /// <summary>Encodes tile by tile, blending each against the RAW (unblended) latents of its top and left neighbours
    /// then cropping the overlap away — the encode-side mirror of the decoder's tiling, sharing its tile grid.</summary>
    private Tensor TiledEncode(IBackend backend, Tensor x, CancellationToken cancel)
    {
        int height = (int)x.Shape[3], width = (int)x.Shape[4], ratio = _config.VaeRatio;
        (int[] ys, int[] yLen, int[] yOverlap) = _config.SplitTiles(height);
        (int[] xs, int[] xLen, int[] xOverlap) = _config.SplitTiles(width);
        if (ys.Length == 1 && xs.Length == 1)
        {
            return EncodeMoments(backend, x);
        }

        Tensor[][] rows = new Tensor[ys.Length][];
        try
        {
            for (int i = 0; i < ys.Length; i++)
            {
                rows[i] = new Tensor[xs.Length];
                for (int j = 0; j < xs.Length; j++)
                {
                    cancel.ThrowIfCancellationRequested();
                    using Tensor tile = SpatialTile(x, ys[i], xs[j], yLen[i], xLen[j]);
                    rows[i][j] = EncodeMoments(backend, tile);
                }
            }

            int channels = (int)rows[0][0].Shape[1], tokens = (int)rows[0][0].Shape[2];
            List<Tensor> rowCanvases = new List<Tensor>(ys.Length);
            try
            {
                for (int i = 0; i < ys.Length; i++)
                {
                    List<Tensor> pieces = new List<Tensor>(xs.Length);
                    try
                    {
                        for (int j = 0; j < xs.Length; j++)
                        {
                            Tensor blended = VaeOps.Clone(rows[i][j]);
                            int planes = channels * tokens;
                            // Blend against the neighbours' RAW latents, matching the reference's bookkeeping — using
                            // an already-blended neighbour would compound the ramp across a row.
                            if (i > 0)
                            {
                                int overlap = yOverlap[i - 1] / ratio;
                                using Tensor tail = LatentTail(rows[i - 1][j], planes, overlap, vertical: true);
                                using Tensor view = BlendView(blended, planes);
                                VaeTiling.BlendVertical(tail, view, overlap);
                            }
                            if (j > 0)
                            {
                                int overlap = xOverlap[j - 1] / ratio;
                                using Tensor tail = LatentTail(rows[i][j - 1], planes, overlap, vertical: false);
                                using Tensor view = BlendView(blended, planes);
                                VaeTiling.BlendHorizontal(tail, view, overlap);
                            }
                            int cropH = i < ys.Length - 1 ? (int)blended.Shape[3] - yOverlap[i] / ratio : (int)blended.Shape[3];
                            int cropW = j < xs.Length - 1 ? (int)blended.Shape[4] - xOverlap[j] / ratio : (int)blended.Shape[4];
                            pieces.Add(CropLatent(blended, cropH, cropW));
                            blended.Dispose();
                        }
                        rowCanvases.Add(ConcatWidth(pieces));
                    }
                    finally
                    {
                        foreach (Tensor t in pieces)
                        {
                            t.Dispose();
                        }
                    }
                }
                return ConcatHeight(rowCanvases);
            }
            finally
            {
                foreach (Tensor t in rowCanvases)
                {
                    t.Dispose();
                }
            }
        }
        finally
        {
            foreach (Tensor[]? row in rows)
            {
                if (row is null)
                {
                    continue;
                }
                foreach (Tensor t in row)
                {
                    t?.Dispose();
                }
            }
        }
    }

    private Tensor EncodeMoments(IBackend backend, Tensor x)
    {
        Tensor cur = _convIn!.Forward(backend, x);
        try
        {
            foreach (Stage stage in _stages)
            {
                foreach (ResBlock block in stage.Blocks)
                {
                    Tensor next = ResidualForward(backend, cur, block);
                    cur.Dispose();
                    cur = next;
                }
                if (stage.Downsample is not null)
                {
                    if (stage.SpaceStride == 2)
                    {
                        // Only the padded copy is read from here on. Releasing the source before the convolution keeps
                        // one activation of this size on the device during the downsample, not two.
                        Tensor padded = SpatialPad(backend, cur);
                        cur.Dispose();
                        cur = padded;
                    }
                    Tensor down = stage.Downsample.Forward(backend, cur);
                    cur.Dispose();
                    cur = down;
                }
            }
            Tensor normed = GroupNormPerFrameSilu(backend, cur, _normOutWeight!, _normOutBias!);
            cur.Dispose();
            Tensor moments = _convOut!.Forward(backend, normed);
            normed.Dispose();
            cur = _quantConv!.Forward(backend, moments);
            moments.Dispose();
            return cur;
        }
        catch
        {
            cur.Dispose();
            throw;
        }
    }

    private Tensor ResidualForward(IBackend backend, Tensor x, ResBlock block)
    {
        Tensor h = GroupNormPerFrameSilu(backend, x, block.Norm1Weight, block.Norm1Bias);
        Tensor c1;
        try
        {
            c1 = block.Conv1.Forward(backend, h);
        }
        finally
        {
            h.Dispose();
        }
        Tensor h2 = GroupNormPerFrameSilu(backend, c1, block.Norm2Weight, block.Norm2Bias);
        c1.Dispose();
        Tensor c2;
        try
        {
            c2 = block.Conv2.Forward(backend, h2);
        }
        finally
        {
            h2.Dispose();
        }
        Tensor shortcut = block.NinShortcut is null ? x : block.NinShortcut.Forward(backend, x);
        try
        {
            Tensor sum = new Tensor(c2.Shape, DType.F32);
            backend.Add(sum, c2, shortcut);
            return sum;
        }
        finally
        {
            c2.Dispose();
            if (!ReferenceEquals(shortcut, x))
            {
                shortcut.Dispose();
            }
        }
    }

    /// <summary>GroupNorm whose statistics are taken per frame rather than per clip, then SiLU. Moving T into the batch
    /// slot leaves the stock op reducing over <c>(C/g, H, W)</c> only; norm and activation share one tensor identity so
    /// the CUDA activation cache cannot serve a stale parent.</summary>
    private Tensor GroupNormPerFrameSilu(IBackend backend, Tensor x, Tensor weight, Tensor bias)
    {
        int c = (int)x.Shape[1], t = (int)x.Shape[2], h = (int)x.Shape[3], w = (int)x.Shape[4];
        int plane = checked(h * w);
        Tensor framed = new Tensor(new TensorShape(t, c, h, w), DType.F32);
        backend.Permute0213(framed, x, c, t, plane);
        Tensor normed = new Tensor(framed.Shape, DType.F32);
        try
        {
            backend.GroupNorm(normed, framed, weight, bias, _config.EncoderNormGroups, _config.EncoderNormEps);
            backend.Silu(normed, normed);
            Tensor outT = new Tensor(x.Shape, DType.F32);
            backend.Permute0213(outT, normed, t, c, plane);
            return outT;
        }
        finally
        {
            framed.Dispose();
            normed.Dispose();
        }
    }

    /// <summary>Mirror-pads one column on the right and one row on the bottom, which the reference does before every
    /// spatially strided downsample so the halved axis covers the full input. Runs on the backend, so a device-resident
    /// activation stays on the device. Reflect excludes the edge element (<c>F.pad(mode="reflect")</c>): the new row is
    /// row <c>h - 2</c> and the new column is column <c>w - 2</c>. Height and width must be at least 2.</summary>
    internal static Tensor PadRightBottomReflect(IBackend backend, Tensor x)
    {
        Tensor outT = new Tensor(new TensorShape([x.Shape[0], x.Shape[1], x.Shape[2], x.Shape[3] + 1, x.Shape[4] + 1]), x.DType);
        try
        {
            backend.Pad(outT, x, new PadSpec(PadMode.Reflect, [0, 0, 0, 0, 0], [0, 0, 0, 1, 1]));
            return outT;
        }
        catch
        {
            outT.Dispose();
            throw;
        }
    }

    /// <summary>Applies the encoder's pixel normalization: [-1, 1] to [0, 1], then ImageNet mean/std.</summary>
    private Tensor NormalizePixels(Tensor rgb)
    {
        int c = (int)rgb.Shape[1], t = (int)rgb.Shape[2], h = (int)rgb.Shape[3], w = (int)rgb.Shape[4];
        Tensor outT = new Tensor(rgb.Shape, DType.F32);
        float* src = (float*)rgb.DataPointer;
        float* dst = (float*)outT.DataPointer;
        long plane = (long)t * h * w;
        for (int ci = 0; ci < c; ci++)
        {
            float mean = _config.PixelMean[ci], std = _config.PixelStd[ci];
            for (long i = 0; i < plane; i++)
            {
                dst[ci * plane + i] = ((src[ci * plane + i] + 1f) * 0.5f - mean) / std;
            }
        }
        return outT;
    }

    /// <summary>Takes the posterior mean (the leading half of the moments) and normalizes it by the stored per-channel
    /// latent statistics, landing in the same space the DiT's own latents live in.</summary>
    private Tensor NormalizeLatents(Tensor moments)
    {
        int t = (int)moments.Shape[2], h = (int)moments.Shape[3], w = (int)moments.Shape[4];
        int channels = _config.LatentChannels;
        Tensor outT = new Tensor(new TensorShape([1L, channels, t, h, w]), DType.F32);
        float* src = (float*)moments.DataPointer;
        float* dst = (float*)outT.DataPointer;
        long plane = (long)t * h * w;
        for (int ci = 0; ci < channels; ci++)
        {
            float mean = _config.LatentsMean[ci], std = _config.LatentsStd[ci];
            for (long i = 0; i < plane; i++)
            {
                dst[ci * plane + i] = (src[ci * plane + i] - mean) / std;
            }
        }
        return outT;
    }

    private static Tensor LastToken(Tensor moments)
    {
        try
        {
            return SliceFrames(moments, (int)moments.Shape[2] - 1, 1);
        }
        finally
        {
            moments.Dispose();
        }
    }

    private static Tensor SliceFrames(Tensor x, int start, int count)
    {
        int c = (int)x.Shape[1], t = (int)x.Shape[2], h = (int)x.Shape[3], w = (int)x.Shape[4];
        Tensor outT = new Tensor(new TensorShape([1L, c, count, h, w]), DType.F32);
        float* src = (float*)x.DataPointer;
        float* dst = (float*)outT.DataPointer;
        long plane = (long)h * w;
        for (int ci = 0; ci < c; ci++)
        {
            Buffer.MemoryCopy(src + ((long)ci * t + start) * plane, dst + (long)ci * count * plane,
                count * plane * 4, count * plane * 4);
        }
        return outT;
    }

    private static Tensor RepeatLastFrame(Tensor x, int extra)
    {
        int c = (int)x.Shape[1], t = (int)x.Shape[2], h = (int)x.Shape[3], w = (int)x.Shape[4];
        Tensor outT = new Tensor(new TensorShape([1L, c, t + extra, h, w]), DType.F32);
        float* src = (float*)x.DataPointer;
        float* dst = (float*)outT.DataPointer;
        long plane = (long)h * w;
        for (int ci = 0; ci < c; ci++)
        {
            Buffer.MemoryCopy(src + (long)ci * t * plane, dst + (long)ci * (t + extra) * plane,
                t * plane * 4, t * plane * 4);
            for (int e = 0; e < extra; e++)
            {
                Buffer.MemoryCopy(src + ((long)ci * t + t - 1) * plane, dst + ((long)ci * (t + extra) + t + e) * plane,
                    plane * 4, plane * 4);
            }
        }
        return outT;
    }

    private static Tensor ConcatFrames(IReadOnlyList<Tensor> parts)
    {
        int c = (int)parts[0].Shape[1], h = (int)parts[0].Shape[3], w = (int)parts[0].Shape[4];
        int total = 0;
        foreach (Tensor p in parts)
        {
            total += (int)p.Shape[2];
        }
        Tensor outT = new Tensor(new TensorShape([1L, c, total, h, w]), DType.F32);
        float* dst = (float*)outT.DataPointer;
        long plane = (long)h * w;
        int cursor = 0;
        foreach (Tensor p in parts)
        {
            int pt = (int)p.Shape[2];
            float* src = (float*)p.DataPointer;
            for (int ci = 0; ci < c; ci++)
            {
                Buffer.MemoryCopy(src + (long)ci * pt * plane, dst + ((long)ci * total + cursor) * plane,
                    pt * plane * 4, pt * plane * 4);
            }
            cursor += pt;
        }
        return outT;
    }

    private static Tensor SpatialTile(Tensor x, int y, int xStart, int tileH, int tileW)
    {
        int c = (int)x.Shape[1], t = (int)x.Shape[2], h = (int)x.Shape[3], w = (int)x.Shape[4];
        Tensor outT = new Tensor(new TensorShape([1L, c, t, tileH, tileW]), DType.F32);
        float* src = (float*)x.DataPointer;
        float* dst = (float*)outT.DataPointer;
        for (long ct = 0; ct < (long)c * t; ct++)
        {
            for (int row = 0; row < tileH; row++)
            {
                Buffer.MemoryCopy(src + ct * h * w + (long)(y + row) * w + xStart,
                    dst + ct * tileH * tileW + (long)row * tileW, tileW * 4, tileW * 4);
            }
        }
        return outT;
    }

    /// <summary>A <c>[1, planes, H, W]</c> view of a latent tile for the blend helpers, which are pure host loops —
    /// safe to write through a view precisely because no device op binds its result to the object it was handed.</summary>
    private static Tensor BlendView(Tensor tile, int planes) =>
        new Tensor((void*)tile.DataPointer, new TensorShape(1, planes, tile.Shape[3], tile.Shape[4]), DType.F32);

    /// <summary>The overlap strip of a neighbouring tile, reshaped to the <c>[1, planes, H, W]</c> view the blend
    /// helpers expect.</summary>
    private static Tensor LatentTail(Tensor tile, int planes, int overlap, bool vertical)
    {
        int h = (int)tile.Shape[3], w = (int)tile.Shape[4];
        using Tensor view = new Tensor((void*)tile.DataPointer, new TensorShape(1, planes, h, w), DType.F32);
        return vertical ? VaeTiling.ExtractTile(view, 1, planes, h - overlap, 0, overlap, w)
            : VaeTiling.ExtractTile(view, 1, planes, 0, w - overlap, h, overlap);
    }

    private static Tensor CropLatent(Tensor x, int cropH, int cropW)
    {
        int c = (int)x.Shape[1], t = (int)x.Shape[2], h = (int)x.Shape[3], w = (int)x.Shape[4];
        if (cropH == h && cropW == w)
        {
            return VaeOps.Clone(x);
        }
        Tensor outT = new Tensor(new TensorShape([1L, c, t, cropH, cropW]), DType.F32);
        float* src = (float*)x.DataPointer;
        float* dst = (float*)outT.DataPointer;
        for (long ct = 0; ct < (long)c * t; ct++)
        {
            for (int row = 0; row < cropH; row++)
            {
                Buffer.MemoryCopy(src + ct * h * w + (long)row * w, dst + ct * cropH * cropW + (long)row * cropW,
                    cropW * 4, cropW * 4);
            }
        }
        return outT;
    }

    private static Tensor ConcatWidth(IReadOnlyList<Tensor> parts)
    {
        int c = (int)parts[0].Shape[1], t = (int)parts[0].Shape[2], h = (int)parts[0].Shape[3];
        int total = 0;
        foreach (Tensor p in parts)
        {
            total += (int)p.Shape[4];
        }
        Tensor outT = new Tensor(new TensorShape([1L, c, t, h, total]), DType.F32);
        float* dst = (float*)outT.DataPointer;
        int cursor = 0;
        foreach (Tensor p in parts)
        {
            int pw = (int)p.Shape[4];
            float* src = (float*)p.DataPointer;
            for (long ct = 0; ct < (long)c * t; ct++)
            {
                for (int row = 0; row < h; row++)
                {
                    Buffer.MemoryCopy(src + ct * h * pw + (long)row * pw,
                        dst + ct * h * total + (long)row * total + cursor, pw * 4, pw * 4);
                }
            }
            cursor += pw;
        }
        return outT;
    }

    private static Tensor ConcatHeight(IReadOnlyList<Tensor> parts)
    {
        int c = (int)parts[0].Shape[1], t = (int)parts[0].Shape[2], w = (int)parts[0].Shape[4];
        int total = 0;
        foreach (Tensor p in parts)
        {
            total += (int)p.Shape[3];
        }
        Tensor outT = new Tensor(new TensorShape([1L, c, t, total, w]), DType.F32);
        float* dst = (float*)outT.DataPointer;
        int cursor = 0;
        foreach (Tensor p in parts)
        {
            int ph = (int)p.Shape[3];
            float* src = (float*)p.DataPointer;
            for (long ct = 0; ct < (long)c * t; ct++)
            {
                Buffer.MemoryCopy(src + ct * ph * w, dst + ct * total * w + (long)cursor * w,
                    (long)ph * w * 4, (long)ph * w * 4);
            }
            cursor += ph;
        }
        return outT;
    }

    /// <summary>One convolution of the checkpoint, recorded in <paramref name="built"/> so a failed load can release it.</summary>
    private static CausalConv3d Conv(List<CausalConv3d> built, IReadOnlyDictionary<string, Tensor> weights, string prefix,
        int padT, int padH, int padW, int strideT = 1, int strideH = 1, int strideW = 1)
    {
        CausalConv3d conv = new CausalConv3d(Require(weights, $"{prefix}.weight"),
            weights.TryGetValue($"{prefix}.bias", out Tensor? bias) ? bias : null, strideT, strideH, strideW, padT,
            padH, padW, replicateFirstPad: false, causal: true, spatialReflectPad: padH > 0 || padW > 0);
        built.Add(conv);
        return conv;
    }

    private static Tensor Require(IReadOnlyDictionary<string, Tensor> weights, string key) =>
        weights.TryGetValue(key, out Tensor? t) ? t
            : throw new ArgumentException($"MiniMax-H3 video VAE encoder is missing '{key}'.");
}
