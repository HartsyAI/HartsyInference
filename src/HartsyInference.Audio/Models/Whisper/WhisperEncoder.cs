using HartsyInference.Audio.Diagnostics;
using HartsyInference.Audio.Layers;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Whisper;

/// <summary>Whisper audio encoder — takes a log-mel spectrogram and produces per-frame hidden states used as cross-attention keys/values by the decoder.</summary>
/// <remarks>Architecture (per <c>WHISPER_ARCHITECTURE.md</c>):
/// <code>
/// mel [B, n_mels, 3000]
///   → Conv1D(k=3, s=1, p=1) + GELU   → [B, d_model, 3000]
///   → Conv1D(k=3, s=2, p=1) + GELU   → [B, d_model, 1500]
///   → transpose to [B, 1500, d_model]
///   → + sinusoidal_pos_embed [1500, d_model]
///   → N × ResidualAttentionBlock (pre-norm self-attn → MLP)
///   → final_layer_norm
///   → [B, 1500, d_model]
/// </code>
///
/// <para>Conv1D is dispatched through <see cref="IBackend.Conv2D"/> by treating the
/// 1-D weight <c>[out, in, k]</c> as a 2-D weight <c>[out, in, 1, k]</c> with
/// <c>strideH = 1, padH = 0</c>. This matches the existing diffusion pattern for
/// running 1-D ops on a 2-D backend.</para>
///
/// <para><b>Attention scale</b>: Whisper's original Python code multiplies Q and K
/// each by <c>head_dim^(-0.25)</c>, which is algebraically identical to the standard
/// <c>head_dim^(-0.5)</c> on QK^T. We use the standard form via
/// <see cref="IBackend.ScaledDotProductAttention"/> and the weights load unchanged.</para>
///
/// <para><b>Key projection has no bias</b> in Whisper: HF safetensors omit <c>self_attn.k_proj.bias</c>, and the
/// shared layer applies one only when a checkpoint stores it (Qwen3-ASR's audio tower does).</para></remarks>
public sealed unsafe class WhisperEncoder : IDisposable
{
    private readonly WhisperConfig _cfg;
    private readonly WhisperEncoderLayer[] _layers;

    // Conv stem
    private Tensor? _conv1Weight;   // [d_model, n_mels, 3] in the file; reshaped to [d_model, n_mels, 1, 3] for Conv2D
    private Tensor? _conv1Bias;
    private Tensor? _conv2Weight;   // [d_model, d_model, 3] → [d_model, d_model, 1, 3]
    private Tensor? _conv2Bias;
    private Tensor? _embedPositions; // [max_audio_positions, d_model] sinusoidal materialized

    // Final layer norm
    private Tensor? _finalLnWeight;
    private Tensor? _finalLnBias;

    // Everything a device op reads, kept resident across forwards. The position table is read through a row view
    // (see PositionRows), which auto-promotes and demotes with the view's own lifetime.
    private Tensor[] _deviceWeights = [];
    private int _streamWarned;

    // One forward at a time, like the pipeline that owns this encoder: a call at another length replaces the view.
    private Tensor? _positionRows;

    private bool _weightsLoaded;
    private int _disposed;

    public WhisperConfig Config => _cfg;

    /// <summary>Creates an encoder with no weights loaded — call <see cref="LoadWeights"/> after construction.</summary>
    public WhisperEncoder(WhisperConfig cfg)
    {
        _cfg = cfg;
        _layers = new WhisperEncoderLayer[cfg.EncoderLayers];
        for (int i = 0; i < cfg.EncoderLayers; i++)
            _layers[i] = new WhisperEncoderLayer(cfg);
    }

    /// <summary>Loads weights from a HuggingFace safetensors dictionary; the default prefix matches the standard HF transformers Whisper save layout (<c>model.encoder.*</c>) — pass a different prefix if your conversion script strips or remaps it.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "model.encoder")
    {
        _conv1Weight = ConvWeight(weights[$"{prefix}.conv1.weight"], _cfg.NumMelBins);
        _conv2Weight = ConvWeight(weights[$"{prefix}.conv2.weight"], _cfg.HiddenSize);
        _conv1Bias = WhisperOps.EnsureF32(weights[$"{prefix}.conv1.bias"]);
        _conv2Bias = WhisperOps.EnsureF32(weights[$"{prefix}.conv2.bias"]);

        _embedPositions = WhisperOps.EnsureF32(weights[$"{prefix}.embed_positions.weight"]);

        for (int i = 0; i < _layers.Length; i++)
            _layers[i].LoadWeights(weights, $"{prefix}.layers.{i}");

        _finalLnWeight = WhisperOps.EnsureF32(weights[$"{prefix}.layer_norm.weight"]);
        _finalLnBias = WhisperOps.EnsureF32(weights[$"{prefix}.layer_norm.bias"]);

        List<Tensor> device = [_conv1Weight, _conv1Bias, _conv2Weight, _conv2Bias];
        foreach (WhisperEncoderLayer layer in _layers) device.AddRange(layer.EnumerateWeights());
        device.Add(_finalLnWeight);
        device.Add(_finalLnBias);
        _deviceWeights = [.. device];
        _weightsLoaded = true;
    }

    /// <summary>Keep the F32 source borrowed. Hand a new cast's storage to the 4-D weight so its owner can release it.</summary>
    private Tensor ConvWeight(Tensor source, int channels)
    {
        TensorShape shape = new(_cfg.HiddenSize, channels, 1, 3);
        if (source.DType == DType.F32) return source.Reshape(shape);
        Tensor cast = WhisperOps.EnsureF32(source);
        try
        {
            return cast.IntoShape(shape);
        }
        catch
        {
            cast.Dispose();
            throw;
        }
    }

    /// <summary>Forward pass: <c>mel [B, n_mels, n_frames]</c> → <c>features [B, n_frames/2, d_model]</c>; <paramref name="mel"/> typically has <c>n_frames = 3000</c> (Whisper's 30-second chunk) but the encoder runs on any frame count for ablations / unit tests.</summary>
    public Tensor Forward(IBackend backend, Tensor mel) => Forward(backend, mel, timer: null);

    /// <summary><see cref="Forward(IBackend, Tensor)"/> with the stem and each layer attributed to <paramref name="timer"/>.</summary>
    internal Tensor Forward(IBackend backend, Tensor mel, StageTimer? timer) => Run(backend, mel, timer, hiddenStates: null);

    /// <summary>Forward pass that keeps every hidden state, as HF's <c>output_hidden_states=True</c> returns them: the
    /// stem plus positions, then the input of each later layer, and last the output of the final layer after the final
    /// LayerNorm (<c>EncoderLayers + 1</c> entries, each <c>[B, n_frames/2, d_model]</c>). The caller owns and
    /// disposes all of them.</summary>
    public Tensor[] ForwardAllHiddenStates(IBackend backend, Tensor mel)
    {
        List<Tensor> states = new(_cfg.EncoderLayers + 1);
        try
        {
            states.Add(Run(backend, mel, timer: null, states));
        }
        catch
        {
            foreach (Tensor state in states) state.Dispose();
            throw;
        }
        return [.. states];
    }

    private Tensor Run(IBackend backend, Tensor mel, StageTimer? timer, List<Tensor>? hiddenStates)
    {
        ThrowIfDisposed();
        if (!_weightsLoaded) throw new InvalidOperationException("Call LoadWeights before Forward.");
        if (mel.Shape.Rank != 3) throw new ArgumentException($"mel must be 3-D [B, n_mels, n_frames]; got rank {mel.Shape.Rank}");
        if ((int)mel.Shape[1] != _cfg.NumMelBins)
            throw new ArgumentException($"mel n_mels {(int)mel.Shape[1]} != config NumMelBins {_cfg.NumMelBins}");

        int batch = (int)mel.Shape[0];
        int nFrames = (int)mel.Shape[2];
        int d = _cfg.HiddenSize;

        // Idempotent, so an eviction since the last forward is simply undone; the biases and norms are below the
        // auto-promotion floor and would otherwise upload on every op.
        WhisperOps.PreloadOrStream(backend, _deviceWeights, "encoder", ref _streamWarned);

        // Stage 1: Conv1 (stride=1, pad=1) + GELU. Treat 1-D conv as Conv2D with H=1.
        // Every Whisper GELU is the exact erf form (F.gelu); backend.Gelu is the tanh approximation.
        Tensor mel4d = mel.Reshape(new TensorShape(batch, _cfg.NumMelBins, 1, nFrames));
        Tensor conv1Out = new(new TensorShape(batch, d, 1, nFrames), DType.F32);
        backend.Conv2D(conv1Out, mel4d, _conv1Weight!, _conv1Bias, strideH: 1, strideW: 1, padH: 0, padW: 1);
        mel4d.Dispose();
        Tensor gelu1 = new(conv1Out.Shape, DType.F32);
        backend.GeluErf(gelu1, conv1Out);
        conv1Out.Dispose();

        // Stage 2: Conv2 (stride=2, pad=1) + GELU.
        int nFrames2 = (nFrames + 2 * 1 - 3) / 2 + 1;
        Tensor conv2Out = new(new TensorShape(batch, d, 1, nFrames2), DType.F32);
        backend.Conv2D(conv2Out, gelu1, _conv2Weight!, _conv2Bias, strideH: 1, strideW: 2, padH: 0, padW: 1);
        gelu1.Dispose();
        Tensor gelu2 = new(conv2Out.Shape, DType.F32);
        backend.GeluErf(gelu2, conv2Out);
        conv2Out.Dispose();

        // Stage 3: transpose [B, d, 1, T] → [B, T, d]. Transpose2D reads the flat buffer with explicit dims, so the
        // H=1 axis needs no Reshape view — which would read the device-resident activation back to the host.
        Tensor transposed = new(new TensorShape(batch, nFrames2, d), DType.F32);
        backend.Transpose2D(transposed, gelu2, d, nFrames2);
        gelu2.Dispose();

        // Stage 4: add sinusoidal positional embedding [n_frames2, d], broadcast over batch.
        // The HF checkpoint stores 1500 positions; we slice the leading nFrames2 rows.
        Tensor hidden = AddPositions(backend, transposed, batch, nFrames2, d);
        timer?.Accumulate("enc.stem");

        // Stage 5: N residual attention blocks.
        for (int i = 0; i < _layers.Length; i++)
        {
            Tensor next = _layers[i].Forward(backend, hidden);
            if (hiddenStates is null) hidden.Dispose();
            else hiddenStates.Add(hidden);
            hidden = next;
            timer?.Accumulate("enc.layer");
        }

        // Stage 6: final layer norm.
        Tensor normed = new(hidden.Shape, DType.F32);
        backend.LayerNorm(normed, hidden, _finalLnWeight!, _finalLnBias!, _cfg.LayerNormEps);
        // The last layer's raw output is not an HF hidden state: only its normed form is.
        hidden.Dispose();
        return normed;
    }

    /// <summary>Adds positions <c>[0, seqLen)</c> of the sinusoidal table to <paramref name="x"/>, disposing it and
    /// returning the sum: one backend add at batch 1 (every Whisper decode), the host loop for larger batches.</summary>
    private Tensor AddPositions(IBackend backend, Tensor x, int batch, int seqLen, int d)
    {
        if (batch != 1)
        {
            AddSinusoidalPosBroadcast(x, _embedPositions!, batch, seqLen, d);
            return x;
        }
        Tensor sum = new(x.Shape, DType.F32);
        backend.Add(sum, x, PositionRows(seqLen));
        x.Dispose();
        return sum;
    }

    /// <summary>A view of the table's leading <paramref name="seqLen"/> rows, kept so its device copy is reused by
    /// every forward at that length (all 1500 for a 30 s window); a different length replaces it.</summary>
    private Tensor PositionRows(int seqLen)
    {
        if (_positionRows is not null && _positionRows.Shape[0] == seqLen)
        {
            return _positionRows;
        }
        if ((long)seqLen > _embedPositions!.Shape[0])
        {
            throw new ArgumentException(
                $"The encoder has {_embedPositions.Shape[0]} positions; {seqLen} frames after the conv stem need more.");
        }
        _positionRows?.Dispose();
        _positionRows = _embedPositions.SliceRows(0, seqLen);
        return _positionRows;
    }

    private static void AddSinusoidalPosBroadcast(Tensor target, Tensor pos, int batch, int seqLen, int hiddenSize)
    {
        float* tPtr = (float*)target.DataPointer;
        float* pPtr = (float*)pos.DataPointer;
        for (int b = 0; b < batch; b++)
            for (int s = 0; s < seqLen; s++)
            {
                int tOff = (b * seqLen + s) * hiddenSize;
                int pOff = s * hiddenSize;
                for (int d = 0; d < hiddenSize; d++) tPtr[tOff + d] += pPtr[pOff + d];
            }
    }

    /// <summary>Enumerates every loaded weight tensor for backend preload.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        if (_conv1Weight is not null) yield return _conv1Weight;
        if (_conv1Bias is not null) yield return _conv1Bias;
        if (_conv2Weight is not null) yield return _conv2Weight;
        if (_conv2Bias is not null) yield return _conv2Bias;
        if (_embedPositions is not null) yield return _embedPositions;
        foreach (WhisperEncoderLayer layer in _layers)
            foreach (Tensor t in layer.EnumerateWeights()) yield return t;
        if (_finalLnWeight is not null) yield return _finalLnWeight;
        if (_finalLnBias is not null) yield return _finalLnBias;
    }

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed) != 0) throw new ObjectDisposedException(nameof(WhisperEncoder));
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            // Cast-allocated tensors (when source was non-F32) are owned by EnsureF32's caller.
            // Pass-through F32 tensors are owned by the safetensors loader. We don't double-dispose.
            // The row view borrows the table's bytes; disposing it only drops its device copy.
            _positionRows?.Dispose();
        }
    }
}

/// <summary>Single Whisper encoder block: pre-norm self-attention, residual, pre-norm MLP, residual (the GPT-2 / CLIP structure).
/// A key bias is applied only when the checkpoint stores one (Whisper has none; Qwen3-ASR's audio tower does).</summary>
internal sealed unsafe class WhisperEncoderLayer
{
    private readonly WhisperConfig _cfg;

    private Tensor? _attnLnWeight;
    private Tensor? _attnLnBias;
    private Tensor? _qWeight;
    private Tensor? _qBias;
    private Tensor? _kWeight;
    private Tensor? _kBias;
    private Tensor? _vWeight;
    private Tensor? _vBias;
    private Tensor? _outWeight;
    private Tensor? _outBias;

    private Tensor? _fc1Weight;
    private Tensor? _fc1Bias;
    private Tensor? _fc2Weight;
    private Tensor? _fc2Bias;
    private Tensor? _finalLnWeight;
    private Tensor? _finalLnBias;
    private AttentionLayer? _attn;

    public WhisperEncoderLayer(WhisperConfig cfg) { _cfg = cfg; }

    /// <summary>Loads the block; norms and biases are cast to F32. With <paramref name="keepMatrixDType"/> the six projection matrices are
    /// used as given (a 16-bit tensor stays 16-bit and the backend's Linear widens it), else they are cast to F32 too.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix, bool keepMatrixDType = false)
    {
        Tensor Matrix(string key) => keepMatrixDType ? weights[key] : WhisperOps.EnsureF32(weights[key]);
        _attnLnWeight = WhisperOps.EnsureF32(weights[$"{prefix}.self_attn_layer_norm.weight"]);
        _attnLnBias = WhisperOps.EnsureF32(weights[$"{prefix}.self_attn_layer_norm.bias"]);
        _qWeight = Matrix($"{prefix}.self_attn.q_proj.weight");
        _qBias = WhisperOps.EnsureF32(weights[$"{prefix}.self_attn.q_proj.bias"]);
        _kWeight = Matrix($"{prefix}.self_attn.k_proj.weight");
        // Whisper's k_proj has no bias; descendants that ship one (Qwen3-ASR's audio tower) get it applied.
        _kBias = weights.TryGetValue($"{prefix}.self_attn.k_proj.bias", out Tensor? kBias) ? WhisperOps.EnsureF32(kBias) : null;
        _vWeight = Matrix($"{prefix}.self_attn.v_proj.weight");
        _vBias = WhisperOps.EnsureF32(weights[$"{prefix}.self_attn.v_proj.bias"]);
        _outWeight = Matrix($"{prefix}.self_attn.out_proj.weight");
        _outBias = WhisperOps.EnsureF32(weights[$"{prefix}.self_attn.out_proj.bias"]);
        _attn = new AttentionLayer(
            new AttentionLayerConfig { Heads = _cfg.NumHeads, KvHeads = _cfg.NumHeads, HeadDim = _cfg.HeadDim, ComputeDType = DType.F32 },
            new AttentionLayerWeights
            {
                Query = _qWeight, QueryBias = _qBias, Key = _kWeight, KeyBias = _kBias, Value = _vWeight, ValueBias = _vBias, Output = _outWeight, OutputBias = _outBias,
            });

        _fc1Weight = Matrix($"{prefix}.fc1.weight");
        _fc1Bias = WhisperOps.EnsureF32(weights[$"{prefix}.fc1.bias"]);
        _fc2Weight = Matrix($"{prefix}.fc2.weight");
        _fc2Bias = WhisperOps.EnsureF32(weights[$"{prefix}.fc2.bias"]);

        _finalLnWeight = WhisperOps.EnsureF32(weights[$"{prefix}.final_layer_norm.weight"]);
        _finalLnBias = WhisperOps.EnsureF32(weights[$"{prefix}.final_layer_norm.bias"]);
    }

    public Tensor Forward(IBackend backend, Tensor hidden, AttentionCallContext attention = default,
        StreamingEncoderAttention? stream = null, int layer = 0)
    {
        int batch = (int)hidden.Shape[0];
        int seqLen = (int)hidden.Shape[1];
        int d = _cfg.HiddenSize;
        TensorShape shape = new(batch, seqLen, d);

        // --- Self-attention sub-block ---
        Tensor normed = new(shape, DType.F32);
        backend.LayerNorm(normed, hidden, _attnLnWeight!, _attnLnBias!, _cfg.LayerNormEps);

        Tensor projected;
        if (stream is null)
        {
            projected = _attn!.Forward(backend, normed, normed, attention with { ReleaseInputs = true });
        }
        else
        {
            using (normed) projected = stream.Forward(backend, _attn!, normed, layer, attention);
        }

        Tensor residual1 = new(shape, DType.F32);
        backend.Add(residual1, hidden, projected);
        projected.Dispose();

        // --- MLP sub-block ---
        Tensor normed2 = new(shape, DType.F32);
        backend.LayerNorm(normed2, residual1, _finalLnWeight!, _finalLnBias!, _cfg.LayerNormEps);

        Tensor fc1 = WhisperOps.ProjectLinear(backend, normed2, _fc1Weight!, _fc1Bias, batch, seqLen, d, _cfg.IntermediateSize);
        normed2.Dispose();
        Tensor activated = new(new TensorShape(batch, seqLen, _cfg.IntermediateSize), DType.F32);
        backend.GeluErf(activated, fc1);
        fc1.Dispose();

        Tensor fc2 = WhisperOps.ProjectLinear(backend, activated, _fc2Weight!, _fc2Bias, batch, seqLen, _cfg.IntermediateSize, d);
        activated.Dispose();

        Tensor residual2 = new(shape, DType.F32);
        backend.Add(residual2, residual1, fc2);
        residual1.Dispose();
        fc2.Dispose();
        return residual2;
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        if (_attnLnWeight is not null) yield return _attnLnWeight;
        if (_attnLnBias is not null) yield return _attnLnBias;
        if (_qWeight is not null) yield return _qWeight;
        if (_qBias is not null) yield return _qBias;
        if (_kWeight is not null) yield return _kWeight;
        if (_kBias is not null) yield return _kBias;
        if (_vWeight is not null) yield return _vWeight;
        if (_vBias is not null) yield return _vBias;
        if (_outWeight is not null) yield return _outWeight;
        if (_outBias is not null) yield return _outBias;
        if (_fc1Weight is not null) yield return _fc1Weight;
        if (_fc1Bias is not null) yield return _fc1Bias;
        if (_fc2Weight is not null) yield return _fc2Weight;
        if (_fc2Bias is not null) yield return _fc2Bias;
        if (_finalLnWeight is not null) yield return _finalLnWeight;
        if (_finalLnBias is not null) yield return _finalLnBias;
    }
}
