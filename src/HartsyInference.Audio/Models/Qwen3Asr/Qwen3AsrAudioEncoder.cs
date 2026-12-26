using HartsyInference.Audio.Layers;
using HartsyInference.Audio.Models.QwenOmni;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Qwen3Asr;

/// <summary>Qwen3-ASR's audio tower (upstream <c>Qwen3ASRAudioEncoder</c>): mel chunks of <c>2 * n_window</c> frames go
/// through three stride-2 Conv2D + GELU layers and <c>conv_out</c>, take sinusoidal positions that restart in every chunk,
/// run through the Whisper-style layers, then <c>ln_post</c>, <c>proj1</c>, GELU and <c>proj2</c>.</summary>
/// <remarks>A short tail chunk is zero-padded to the longest chunk before the convs, as upstream's <c>pad_sequence</c> does, so its
/// valid rows see the same padded neighbours. <see cref="Qwen3AsrAttentionSpan.Full"/> attends across the whole clip, which is
/// what upstream's eager and SDPA paths do (the encoder passes them no mask); <see cref="Qwen3AsrAttentionSpan.Windowed"/>
/// attends within <c>n_window_infer</c>-frame windows, the flash-attention varlen path.</remarks>
public sealed unsafe class Qwen3AsrAudioEncoder : IDisposable
{
    // Chunks convolved per backend call: bounds the stem's activations on long clips without changing any value.
    private const int ConvGroup = 16;

    private static readonly string[] Projections = ["q_proj", "k_proj", "v_proj", "out_proj"];

    private readonly Qwen3AsrAudioConfig _cfg;
    private readonly WhisperEncoderLayer[] _layers;
    private readonly Tensor _positions;
    private readonly List<Tensor> _casts = [];
    private Tensor[] _deviceWeights = [];
    private Tensor? _conv1Weight;
    private Tensor? _conv1Bias;
    private Tensor? _conv2Weight;
    private Tensor? _conv2Bias;
    private Tensor? _conv3Weight;
    private Tensor? _conv3Bias;
    private Tensor? _convOutWeight;
    private Tensor? _lnPostWeight;
    private Tensor? _lnPostBias;
    private Tensor? _proj1Weight;
    private Tensor? _proj1Bias;
    private Tensor? _proj2Weight;
    private Tensor? _proj2Bias;
    private bool _loaded;
    private int _streamWarned;
    private int _disposed;

    /// <summary>Creates the tower with its position table and no weights; call <see cref="LoadWeights"/>.</summary>
    public Qwen3AsrAudioEncoder(Qwen3AsrAudioConfig cfg)
    {
        ArgumentNullException.ThrowIfNull(cfg);
        cfg.Validate();
        _cfg = cfg;
        WhisperConfig layerCfg = cfg.ToWhisperLayerConfig();
        _layers = new WhisperEncoderLayer[cfg.Layers];
        for (int i = 0; i < _layers.Length; i++) _layers[i] = new WhisperEncoderLayer(layerCfg);
        int rows = cfg.TokensPerChunk;
        _positions = new Tensor(new TensorShape(rows, cfg.DModel), DType.F32);
        QwenOmniAudioEncoder.FillSinusoids(new Span<float>((float*)_positions.DataPointer, rows * cfg.DModel), rows, cfg.DModel);
    }

    /// <summary>The tower configuration.</summary>
    public Qwen3AsrAudioConfig Config => _cfg;

    /// <summary>Every checkpoint key (relative to the prefix) with its expected shape.</summary>
    public IEnumerable<(string Key, long[] Shape)> ExpectedWeights()
    {
        int d = _cfg.DModel;
        int c = _cfg.DownsampleHiddenSize;
        yield return ("conv2d1.weight", [c, 1, 3, 3]);
        yield return ("conv2d1.bias", [c]);
        yield return ("conv2d2.weight", [c, c, 3, 3]);
        yield return ("conv2d2.bias", [c]);
        yield return ("conv2d3.weight", [c, c, 3, 3]);
        yield return ("conv2d3.bias", [c]);
        yield return ("conv_out.weight", [d, (long)c * _cfg.ConvFrequencyRows]);
        for (int i = 0; i < _cfg.Layers; i++)
        {
            string p = $"layers.{i}";
            yield return ($"{p}.self_attn_layer_norm.weight", [d]);
            yield return ($"{p}.self_attn_layer_norm.bias", [d]);
            foreach (string proj in Projections)
            {
                yield return ($"{p}.self_attn.{proj}.weight", [d, d]);
                yield return ($"{p}.self_attn.{proj}.bias", [d]);
            }
            yield return ($"{p}.fc1.weight", [_cfg.FfnDim, d]);
            yield return ($"{p}.fc1.bias", [_cfg.FfnDim]);
            yield return ($"{p}.fc2.weight", [d, _cfg.FfnDim]);
            yield return ($"{p}.fc2.bias", [d]);
            yield return ($"{p}.final_layer_norm.weight", [d]);
            yield return ($"{p}.final_layer_norm.bias", [d]);
        }
        yield return ("ln_post.weight", [d]);
        yield return ("ln_post.bias", [d]);
        yield return ("proj1.weight", [d, d]);
        yield return ("proj1.bias", [d]);
        yield return ("proj2.weight", [_cfg.OutputDim, d]);
        yield return ("proj2.bias", [_cfg.OutputDim]);
    }

    /// <summary>The dtype the tower's matrices are held in (<see cref="LoadWeights"/>); convolutions, norms and biases are F32.</summary>
    public DType MatrixDType { get; private set; } = DType.F32;

    /// <summary>Whether the tower can hold its matrices in <paramref name="dtype"/>: F32, BF16 or F16.</summary>
    public static bool IsMatrixDType(DType dtype) => dtype == DType.F32 || dtype == DType.BF16 || dtype == DType.F16;

    /// <summary>Loads the tower, failing before any state changes if a key is missing or mis-shaped. The 2-D matrices (the stem's
    /// <c>conv_out</c>, every layer's projections and MLP, <c>proj1</c>, <c>proj2</c>) are held in <paramref name="matrixDType"/>, taken as
    /// stored when the checkpoint already has it (null: F32); the convolutions, norms and biases are F32.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "thinker.audio_tower", DType? matrixDType = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        DType held = matrixDType ?? DType.F32;
        if (!IsMatrixDType(held))
        {
            throw new ArgumentException($"The audio tower holds its matrices in F32, BF16 or F16, not {held}.", nameof(matrixDType));
        }
        List<string> problems = [];
        foreach ((string key, long[] shape) in ExpectedWeights())
        {
            string full = $"{prefix}.{key}";
            if (!weights.TryGetValue(full, out Tensor? t)) problems.Add($"missing {full}");
            else if (!new TensorShape(shape).Equals(t.Shape)) problems.Add($"{full} has shape {t.Shape}, expected [{string.Join(", ", shape)}]");
        }
        if (problems.Count > 0)
        {
            throw new InvalidOperationException(
                $"Qwen3-ASR audio tower weights are invalid ({problems.Count} problems): {string.Join("; ", problems.Take(8))}");
        }
        // Cast once into tensors this tower owns, so Dispose releases the copies made from the checkpoint's dtype.
        ReleaseCasts();
        Dictionary<string, Tensor> f32 = new(StringComparer.Ordinal);
        foreach ((string key, long[] shape) in ExpectedWeights())
        {
            Tensor source = weights[$"{prefix}.{key}"];
            Tensor cast = Cast(source, shape.Length == 2 ? held : DType.F32);
            if (!ReferenceEquals(cast, source)) _casts.Add(cast);
            f32[key] = cast;
        }
        _conv1Weight = f32["conv2d1.weight"];
        _conv1Bias = f32["conv2d1.bias"];
        _conv2Weight = f32["conv2d2.weight"];
        _conv2Bias = f32["conv2d2.bias"];
        _conv3Weight = f32["conv2d3.weight"];
        _conv3Bias = f32["conv2d3.bias"];
        _convOutWeight = f32["conv_out.weight"];
        for (int i = 0; i < _layers.Length; i++) _layers[i].LoadWeights(f32, $"layers.{i}", keepMatrixDType: true);
        _lnPostWeight = f32["ln_post.weight"];
        _lnPostBias = f32["ln_post.bias"];
        _proj1Weight = f32["proj1.weight"];
        _proj1Bias = f32["proj1.bias"];
        _proj2Weight = f32["proj2.weight"];
        _proj2Bias = f32["proj2.bias"];
        List<Tensor> device = [_conv1Weight, _conv1Bias, _conv2Weight, _conv2Bias, _conv3Weight, _conv3Bias, _convOutWeight,
            _lnPostWeight, _lnPostBias, _proj1Weight, _proj1Bias, _proj2Weight, _proj2Bias];
        foreach (WhisperEncoderLayer layer in _layers) device.AddRange(layer.EnumerateWeights());
        _deviceWeights = [.. device];
        MatrixDType = held;
        _loaded = true;
    }

    /// <summary>The weights, for <see cref="IBackend.PreloadWeights"/>/<see cref="IBackend.FreeWeights"/> around a stage.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _deviceWeights;

    /// <summary>Encodes the first <paramref name="frames"/> columns of <paramref name="mel"/> <c>[NumMelBins, T]</c> to
    /// <c>[1, AudioTokens(frames), OutputDim]</c>; the caller owns the result.</summary>
    public Tensor Forward(IBackend backend, Tensor mel, int frames, Qwen3AsrAttentionSpan span = Qwen3AsrAttentionSpan.Full)
        => Encode(backend, mel, frames, span, default, default);

    /// <summary>Run a single attention segment with caller-supplied rotary positions in place of stem sinusoids.</summary>
    internal Tensor ForwardRotary(IBackend backend, Tensor mel, int frames, AttentionCallContext attention, ReadOnlySpan<int> outputRows)
        => Encode(backend, mel, frames, Qwen3AsrAttentionSpan.Full, attention, outputRows);

    /// <summary>One complete convolution block. The caller commits or resets the stream after the projection head.</summary>
    internal Tensor ForwardBlock(IBackend backend, Tensor mel, AttentionCallContext attention, StreamingEncoderAttention stream,
        CancellationToken cancellationToken)
        => Encode(backend, mel, _cfg.ChunkFrames, Qwen3AsrAttentionSpan.Full, attention, default, stream, cancellationToken);

    private Tensor Encode(IBackend backend, Tensor mel, int frames, Qwen3AsrAttentionSpan span,
        AttentionCallContext attention, ReadOnlySpan<int> outputRows, StreamingEncoderAttention? stream = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(mel);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!_loaded) throw new InvalidOperationException("Call LoadWeights before Forward.");
        if (mel.DType != DType.F32 || mel.Shape.Rank != 2 || (int)mel.Shape[0] != _cfg.NumMelBins)
            throw new ArgumentException($"mel must be F32 [{_cfg.NumMelBins}, T]; got {mel.Shape} {mel.DType}.", nameof(mel));
        int stride = (int)mel.Shape[1];
        if (frames < 1 || frames > stride) throw new ArgumentOutOfRangeException(nameof(frames), $"frames {frames} outside [1, {stride}].");

        WhisperOps.PreloadOrStream(backend, _deviceWeights, "qwen3-asr-audio", ref _streamWarned);
        int chunkFrames = _cfg.ChunkFrames;
        int fullChunks = frames / chunkFrames;
        int tail = frames % chunkFrames;
        int chunks = fullChunks + (tail > 0 ? 1 : 0);
        // Upstream pads every chunk to the longest one; that is a full chunk whenever there is one.
        int padded = fullChunks > 0 ? chunkFrames : tail;
        int rowsPerChunk = Qwen3AsrAudioConfig.Stem(padded);
        int tokens = _cfg.AudioTokens(frames);

        int[] valid = new int[tokens];
        for (int c = 0, k = 0; c < chunks; c++)
        {
            int length = c < fullChunks ? chunkFrames : tail;
            int rows = Qwen3AsrAudioConfig.Stem(length);
            for (int r = 0; r < rows; r++) valid[k++] = c * rowsPerChunk + r;
        }
        // Upstream sizes a window from the padded chunk's row count, so a clip of one short chunk gets a short window.
        int window = span == Qwen3AsrAttentionSpan.Full ? tokens : rowsPerChunk * (_cfg.NWindowInfer / chunkFrames);
        bool addPositions = attention.QueryRotation.Kind == QkRotationKind.None;
        using Tensor stem = RunStem(backend, mel, stride, frames, chunks, padded, addPositions);
        using Tensor attended = RunLayers(backend, stem, valid, window, attention, stream, cancellationToken);
        if (outputRows.IsEmpty) return Head(backend, attended, tokens);

        // The projection head acts independently on each row.
        using Tensor selected = new(new TensorShape(1, outputRows.Length, _cfg.DModel), DType.F32);
        backend.GatherRows(selected, attended, outputRows);
        return Head(backend, selected, outputRows.Length);
    }

    /// <summary>The stem over all chunks with optional additive positions, shaped <c>[chunks * Stem(padded), DModel]</c>.</summary>
    private Tensor RunStem(IBackend backend, Tensor mel, int stride, int frames, int chunks, int padded, bool addPositions)
    {
        int d = _cfg.DModel;
        int rows = Qwen3AsrAudioConfig.Stem(padded);
        List<Tensor> parts = [];
        try
        {
            for (int first = 0; first < chunks; first += ConvGroup)
            {
                int count = Math.Min(ConvGroup, chunks - first);
                parts.Add(RunStemGroup(backend, mel, stride, frames, first, count, padded, addPositions));
            }
            Tensor joined;
            if (parts.Count == 1)
            {
                joined = parts[0];
                parts.Clear();
            }
            else
            {
                joined = new Tensor(new TensorShape((long)chunks * rows, d), DType.F32);
                backend.Concat(joined, [.. parts], 0);
            }
            return joined;
        }
        finally
        {
            foreach (Tensor part in parts) part.Dispose();
        }
    }

    private Tensor RunStemGroup(IBackend backend, Tensor mel, int stride, int frames, int firstChunk, int count, int padded, bool addPositions)
    {
        int bins = _cfg.NumMelBins;
        int chunkFrames = _cfg.ChunkFrames;
        int ch = _cfg.DownsampleHiddenSize;
        Tensor input = new(new TensorShape(count, 1, bins, padded), DType.F32);
        float* src = (float*)mel.DataPointer;
        float* dst = (float*)input.DataPointer;
        new Span<float>(dst, count * bins * padded).Clear();
        for (int c = 0; c < count; c++)
        {
            int start = (firstChunk + c) * chunkFrames;
            int length = Math.Min(padded, frames - start);
            for (int m = 0; m < bins; m++)
            {
                Buffer.MemoryCopy(src + (long)m * stride + start, dst + ((long)c * bins + m) * padded, length * 4L, length * 4L);
            }
        }
        Tensor x = Conv(backend, input, _conv1Weight!, _conv1Bias!, count, ch, bins, padded);
        input.Dispose();
        int h = Qwen3AsrAudioConfig.ConvOut(bins);
        int w = Qwen3AsrAudioConfig.ConvOut(padded);
        Tensor y = Conv(backend, x, _conv2Weight!, _conv2Bias!, count, ch, h, w);
        x.Dispose();
        h = Qwen3AsrAudioConfig.ConvOut(h);
        w = Qwen3AsrAudioConfig.ConvOut(w);
        Tensor z = Conv(backend, y, _conv3Weight!, _conv3Bias!, count, ch, h, w);
        y.Dispose();
        h = Qwen3AsrAudioConfig.ConvOut(h);
        w = Qwen3AsrAudioConfig.ConvOut(w);

        // [count, ch, h, w] -> [count * w, ch * h]: upstream permutes to (b, t, c, f) and flattens c-major.
        int features = ch * h;
        Tensor seq = new(new TensorShape((long)count * w, features), DType.F32);
        backend.Transpose2D(seq, z, features, w);
        z.Dispose();
        int d = _cfg.DModel;
        Tensor projected = new(new TensorShape((long)count * w, d), DType.F32);
        backend.Linear(projected, seq, _convOutWeight!, null);
        seq.Dispose();

        if (!addPositions) return projected;
        Tensor pos = new(projected.Shape, DType.F32);
        float* pSrc = (float*)_positions.DataPointer;
        float* pDst = (float*)pos.DataPointer;
        long rowBytes = (long)w * d * 4L;
        for (int c = 0; c < count; c++) Buffer.MemoryCopy(pSrc, pDst + (long)c * w * d, rowBytes, rowBytes);
        Tensor summed = new(projected.Shape, DType.F32);
        backend.Add(summed, projected, pos);
        projected.Dispose();
        pos.Dispose();
        return summed;
    }

    private static Tensor Conv(IBackend backend, Tensor input, Tensor weight, Tensor bias, int count, int channels, int h, int w)
    {
        Tensor conv = new(new TensorShape(count, channels, Qwen3AsrAudioConfig.ConvOut(h), Qwen3AsrAudioConfig.ConvOut(w)), DType.F32);
        backend.Conv2D(conv, input, weight, bias, strideH: 2, strideW: 2, padH: 1, padW: 1);
        Tensor act = new(conv.Shape, DType.F32);
        backend.GeluErf(act, conv);
        conv.Dispose();
        return act;
    }

    /// <summary>The encoder layers over the <paramref name="valid"/> rows of <paramref name="stem"/>, attending within blocks of
    /// <paramref name="window"/> rows; returns <c>[1, valid.Length, DModel]</c>.</summary>
    private Tensor RunLayers(IBackend backend, Tensor stem, int[] valid, int window, AttentionCallContext attention,
        StreamingEncoderAttention? stream, CancellationToken cancellationToken)
    {
        int d = _cfg.DModel;
        int tokens = valid.Length;
        List<Tensor> blocks = [];
        try
        {
            for (int start = 0; start < tokens; start += window)
            {
                int length = Math.Min(window, tokens - start);
                using Tensor block = new(new TensorShape(1, length, d), DType.F32);
                backend.GatherRows(block, stem, valid.AsSpan(start, length));
                blocks.Add(Layers(backend, block, attention, stream, cancellationToken));
            }
            if (blocks.Count == 1)
            {
                Tensor only = blocks[0];
                blocks.Clear();
                return only;
            }
            Tensor joined = new(new TensorShape(1, tokens, d), DType.F32);
            backend.Concat(joined, [.. blocks], 1);
            return joined;
        }
        finally
        {
            foreach (Tensor block in blocks) block.Dispose();
        }
    }

    private Tensor Layers(IBackend backend, Tensor input, AttentionCallContext attention, StreamingEncoderAttention? stream,
        CancellationToken cancellationToken)
    {
        Tensor x = input;
        try
        {
            for (int i = 0; i < _layers.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Tensor next = _layers[i].Forward(backend, x, attention, stream, i);
                if (!ReferenceEquals(x, input)) x.Dispose();
                x = next;
            }
            return x;
        }
        catch
        {
            if (!ReferenceEquals(x, input)) x.Dispose();
            throw;
        }
    }

    /// <summary><c>ln_post</c>, <c>proj1</c>, GELU, <c>proj2</c>: <c>[1, tokens, OutputDim]</c>.</summary>
    private Tensor Head(IBackend backend, Tensor hidden, int tokens)
    {
        int d = _cfg.DModel;
        Tensor normed = new(new TensorShape(1, tokens, d), DType.F32);
        backend.LayerNorm(normed, hidden, _lnPostWeight!, _lnPostBias!, _cfg.LayerNormEps);
        Tensor p1 = new(new TensorShape(1, tokens, d), DType.F32);
        backend.Linear(p1, normed, _proj1Weight!, _proj1Bias);
        normed.Dispose();
        Tensor act = new(p1.Shape, DType.F32);
        backend.GeluErf(act, p1);
        p1.Dispose();
        Tensor output = new(new TensorShape(1, tokens, _cfg.OutputDim), DType.F32);
        backend.Linear(output, act, _proj2Weight!, _proj2Bias);
        act.Dispose();
        return output;
    }

    /// <summary><paramref name="source"/> in <paramref name="target"/>: itself when it already is, else a copy the caller owns (BF16 and F16
    /// convert through F32, which holds both exactly).</summary>
    private static Tensor Cast(Tensor source, DType target)
    {
        if (source.DType == target) return source;
        if (source.DType == DType.F32 || target == DType.F32) return source.CastTo(target);
        using Tensor wide = source.CastTo(DType.F32);
        return wide.CastTo(target);
    }

    private void ReleaseCasts()
    {
        foreach (Tensor cast in _casts) cast.Dispose();
        _casts.Clear();
        _loaded = false;
    }

    /// <summary>Releases the position table and the copies <see cref="LoadWeights"/> cast; tensors it took as stored stay with its
    /// caller.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _positions.Dispose();
        ReleaseCasts();
    }
}
