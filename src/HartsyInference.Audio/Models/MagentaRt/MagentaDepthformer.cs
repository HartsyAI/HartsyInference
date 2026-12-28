using HartsyInference.Audio.Layers;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Ckpt = HartsyInference.Audio.Models.MagentaRt.MagentaDepthformerCheckpoint;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>The Magenta RT depthformer (upstream <c>magenta_rt.jax.depthformer.EncoderDecoder</c> with its streaming sampler),
/// one frame at a time: the encoder embeds the frame's conditioning ids and runs its windowed self-attention, the temporal
/// decoder reads the previous output frame and attends to its own past and to the encoder output, and the depth decoder
/// produces the frame's codebooks one after another, each read back as the next depth input.</summary>
/// <remarks>Every window is a <see cref="Core.Layers.Attention.RingKvCache"/> of past frames plus the current one, with
/// sink logits and RoPE at the frame index; temporal self-attention weights its values by key distance as upstream's
/// distance-aware dropout does at evaluation. Embedding tables are read on the host, so a step uploads one row per stack.
/// Batch 1: classifier-free guidance runs one session per guidance stream.</remarks>
public sealed class MagentaDepthformer : IDisposable
{
    private readonly List<Tensor> _owned = [];
    private readonly SafeTensorsLoader? _file;
    private readonly Tensor _styleTable, _styleProjection, _regularTable, _encoderNormScale, _encoderNormBias;
    private readonly Tensor _decoderTable, _depthAdapter, _depthNormScale, _depthNormBias, _logitsWeight, _logitsBias;
    private readonly SandwichNormAttention[] _encoderAttention, _temporalSelf, _temporalCross, _depthAttention;
    private readonly SandwichNormFeedForward[] _encoderFeedForward, _temporalFeedForward, _depthFeedForward;
    private bool _disposed;

    private MagentaDepthformer(MagentaDepthformerConfig config, Func<string, Tensor> source, SafeTensorsLoader? file)
    {
        Config = config;
        _file = file;
        MagentaWeightReader reader = new(source, config, _owned);
        float eps = config.NormEpsilon;
        try
        {
            _styleTable = reader.Float(Ckpt.StyleTable);
            _styleProjection = reader.Kernel(Ckpt.StyleProjection);
            _regularTable = reader.Float(Ckpt.RegularTable);
            _encoderNormScale = reader.Float(Ckpt.EncoderNorm + "scale");
            _encoderNormBias = reader.Float(Ckpt.EncoderNorm + "bias");
            _decoderTable = reader.Float(Ckpt.DecoderTable);
            _depthAdapter = reader.Kernel(Ckpt.DepthBody + "depth_input_adapter/kernel");
            _depthNormScale = reader.Float(Ckpt.DepthBody + "final_ln/scale");
            _depthNormBias = reader.Float(Ckpt.DepthBody + "final_ln/bias");
            _logitsWeight = reader.Kernel(Ckpt.DepthBody + "to_logits/kernel");
            _logitsBias = reader.Float(Ckpt.DepthBody + "to_logits/bias");
            _encoderAttention = Build(config.Encoder.Layers, i => reader.Attention(
                Ckpt.EncoderLayer(i) + "self_attention/", config.Encoder, eps, sinks: true));
            _encoderFeedForward = Build(config.Encoder.Layers, i => reader.FeedForward(
                Ckpt.EncoderLayer(i) + "ffn/", config.Encoder, eps));
            _temporalSelf = Build(config.Temporal.Layers, i => reader.Attention(
                Ckpt.TemporalLayer(i) + "self_attention/", config.Temporal, eps, sinks: true));
            _temporalCross = Build(config.Temporal.Layers, i => reader.Attention(
                Ckpt.TemporalLayer(i) + "cross_attention/", config.Temporal, eps, sinks: true));
            _temporalFeedForward = Build(config.Temporal.Layers, i => reader.FeedForward(
                Ckpt.TemporalLayer(i) + "ffn/", config.Temporal, eps));
            _depthAttention = Build(config.Depth.Layers, i => reader.Attention(
                Ckpt.DepthLayer(i) + "self_attention/", config.Depth, eps, sinks: false));
            _depthFeedForward = Build(config.Depth.Layers, i => reader.FeedForward(
                Ckpt.DepthLayer(i) + "ffn/", config.Depth, eps));
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The model's shape.</summary>
    public MagentaDepthformerConfig Config { get; }

    /// <summary>Builds the model from tensors served by name; borrowed tensors must outlive the model.</summary>
    public static MagentaDepthformer FromTensors(MagentaDepthformerConfig config, Func<string, Tensor> source)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(source);
        return new MagentaDepthformer(config, source, null);
    }

    /// <summary>Opens upstream's checkpoint (<c>mrt3_base.safetensors</c>, F32) or an ahead-of-time cast of it (BF16 or F16
    /// projections), memory-mapped; the model keeps the file open while it lives.</summary>
    public static MagentaDepthformer Open(string path, MagentaDepthformerConfig? config = null) =>
        Open(path, config ?? MagentaDepthformerConfig.Base, null);

    /// <summary>Validate the open mapping before copying kernels. A service can recheck both this model
    /// and its decoder against live budgets without reopening either file.</summary>
    internal static MagentaDepthformer Open(string path, MagentaDepthformerConfig config,
        Action<long, long, long>? admit)
    {
        SafeTensorsLoader file = new();
        try
        {
            file.Load(path);
            (long owned, long preload) = Ckpt.WeightBytes(config, file.Descriptors);
            admit?.Invoke(file.MappedBytes, owned, preload);
            return new MagentaDepthformer(config, file.GetTensor, file);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    /// <summary>A new stream at frame 0.</summary>
    public MagentaDepthformerSession CreateSession()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new MagentaDepthformerSession(Config);
    }

    /// <summary>Every weight the backend reads, for <see cref="IBackend.PreloadWeights"/>; the embedding tables are read on the
    /// host and are not among them.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Tensor[] top = [_styleProjection, _encoderNormScale, _encoderNormBias, _depthAdapter, _depthNormScale, _depthNormBias,
            _logitsWeight, _logitsBias];
        IEnumerable<Tensor> layers = _encoderAttention.Concat(_temporalSelf).Concat(_temporalCross).Concat(_depthAttention)
            .SelectMany(static a => a.Tensors)
            .Concat(_encoderFeedForward.Concat(_temporalFeedForward).Concat(_depthFeedForward).SelectMany(static f => f.Tensors));
        return top.Concat(layers);
    }

    /// <summary>One frame: encodes <paramref name="inputIds"/>, steps the temporal decoder on the previous frame, and runs the
    /// depth decoder, asking <paramref name="pick"/> for each codebook's code given its capped logits <c>[1, codebookSize]</c>
    /// (the codebook's own ids only). Returns the frame as absolute ids, which also become the session's previous frame.</summary>
    public int[] Step(IBackend backend, MagentaDepthformerSession session, ReadOnlySpan<int> inputIds, Func<int, Tensor, int> pick)
    {
        ArgumentNullException.ThrowIfNull(pick);
        using Tensor encoded = Encode(backend, session, inputIds);
        using Tensor input = EmbedFrame(session.PreviousFrame);
        using Tensor temporal = TemporalStep(backend, session, input, encoded);
        int[] frame = new int[Config.Codebooks];
        BeginDepth(session);
        for (int q = 0; q < Config.Codebooks; q++)
        {
            // The first step borrows temporal. Every later step owns the preceding code's
            // embedding, including when sampling is cancelled or rejects the next code.
            using Tensor? previous = q == 0 ? null : EmbedId(frame[q - 1]);
            int code;
            using (Tensor hidden = DepthStep(backend, session, previous ?? temporal))
            using (Tensor logits = Logits(backend, hidden, q))
                code = pick(q, logits);
            if ((uint)code >= (uint)Config.CodebookSize)
                throw new InvalidOperationException($"Codebook {q} was given code {code}; it has {Config.CodebookSize}.");
            frame[q] = Config.CodebookStart(q) + code;
        }
        session.PreviousFrame = frame;
        return frame;
    }

    /// <summary>The encoder for one frame of <see cref="MagentaDepthformerConfig.InputChannels"/> input ids: the mean of the
    /// style branch (summed style rows, projected) and the regular branch (mean of every other channel's row), the encoder
    /// layers, then the final layer norm. Returns <c>[1, width]</c>.</summary>
    public Tensor Encode(IBackend backend, MagentaDepthformerSession session, ReadOnlySpan<int> inputIds)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        MagentaDepthformerConfig c = Config;
        if (inputIds.Length != c.InputChannels)
            throw new ArgumentException($"A frame has {c.InputChannels} input ids; got {inputIds.Length}.", nameof(inputIds));
        int width = c.Encoder.Width;
        using Tensor style = new(new TensorShape(1, c.StyleEmbedding), DType.F32);
        using Tensor regular = new(new TensorShape(1, width), DType.F32);
        Span<float> styleSum = style.AsSpan<float>();
        ReadOnlySpan<float> styleTable = _styleTable.AsReadOnlySpan<float>();
        for (int level = 0; level < c.StyleLevels; level++)
        {
            int id = inputIds[level];
            if ((uint)id >= (uint)c.StyleVocab) throw new ArgumentOutOfRangeException(nameof(inputIds), $"Style level {level} id {id}.");
            AddRow(styleTable, (level * c.StyleVocab) + id, styleSum);
        }
        Span<float> regularMean = regular.AsSpan<float>();
        ReadOnlySpan<float> regularTable = _regularTable.AsReadOnlySpan<float>();
        int channels = c.RegularVocab.Count;
        for (int channel = 0; channel < channels; channel++)
            AddRow(regularTable, c.RegularRow(channel, inputIds[c.StyleLevels + channel]), regularMean);
        float inverse = 1f / channels;
        for (int i = 0; i < width; i++) regularMean[i] *= inverse;

        Tensor x = new(new TensorShape(1, width), DType.F32);
        try
        {
            backend.Linear(x, style, _styleProjection, null);
            backend.Add(x, x, regular);
            backend.Scale(x, x, 0.5f);
            RotaryStep encoderStep = new(c.Encoder, session.Encoder.Steps, c.RopeWavelength);
            using (encoderStep)
            {
                for (int layer = 0; layer < c.Encoder.Layers; layer++)
                {
                    x = Replace(x, _encoderAttention[layer].SelfStep(backend, x, session.Encoder, layer, encoderStep.Cos, encoderStep.Sin));
                    x = Replace(x, _encoderFeedForward[layer].Forward(backend, x));
                }
            }
            session.Encoder.Advance();
            return FinalNorm(backend, x, _encoderNormScale, _encoderNormBias);
        }
        finally
        {
            x.Dispose();
        }
    }

    /// <summary>The temporal decoder's input for <paramref name="frame"/> (absolute ids): the mean of the frame's embeddings,
    /// each scaled by √width. Returns <c>[1, width]</c> on the host.</summary>
    public Tensor EmbedFrame(ReadOnlySpan<int> frame)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int width = Config.Temporal.Width;
        float scale = (float)Math.Sqrt(width);
        Tensor input = new(new TensorShape(1, width), DType.F32);
        try
        {
            Span<float> mean = input.AsSpan<float>();
            ReadOnlySpan<float> table = _decoderTable.AsReadOnlySpan<float>();
            foreach (int id in frame)
            {
                ReadOnlySpan<float> row = Row(table, id, width);
                for (int i = 0; i < width; i++) mean[i] += row[i] * scale;
            }
            float inverse = 1f / frame.Length;
            for (int i = 0; i < width; i++) mean[i] *= inverse;
            return input;
        }
        catch
        {
            input.Dispose();
            throw;
        }
    }

    /// <summary>One temporal decoder step on <paramref name="input"/> with this frame's <paramref name="encoded"/> encoder
    /// output appended to the cross-attention window. Returns <c>[1, width]</c>.</summary>
    public Tensor TemporalStep(IBackend backend, MagentaDepthformerSession session, Tensor input, Tensor encoded)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        MagentaDepthformerConfig c = Config;
        // The caller keeps the input; every later activation is this step's own.
        Tensor x = input;
        using RotaryStep self = new(c.Temporal, session.Temporal.Steps, c.RopeWavelength);
        using RotaryStep cross = new(c.Temporal, session.Cross.Steps, c.RopeWavelength);
        try
        {
            for (int layer = 0; layer < c.Temporal.Layers; layer++)
            {
                Tensor attended = _temporalSelf[layer].SelfStep(backend, x, session.Temporal, layer, self.Cos, self.Sin, session.Weighting);
                x = ReferenceEquals(x, input) ? attended : Replace(x, attended);
                _temporalCross[layer].AppendSource(backend, encoded, session.Cross, layer, cross.Cos, cross.Sin);
                x = Replace(x, _temporalCross[layer].CrossStep(backend, x, session.Cross, layer, self.Cos, self.Sin));
                x = Replace(x, _temporalFeedForward[layer].Forward(backend, x));
            }
            session.Temporal.Advance();
            session.Cross.Advance();
            return x;
        }
        catch
        {
            if (!ReferenceEquals(x, input)) x.Dispose();
            throw;
        }
    }

    /// <summary>Starts a frame's depth sequence at position 0.</summary>
    public void BeginDepth(MagentaDepthformerSession session)
    {
        ArgumentNullException.ThrowIfNull(session);
        session.Depth.Reset();
    }

    /// <summary>One depth decoder step on <paramref name="input"/> <c>[1, temporal width]</c> (the temporal output for the first
    /// codebook, the embedded previous code after it): the input adapter, the depth layers and the final layer norm.
    /// Returns the hidden state <c>[1, depth width]</c>.</summary>
    public Tensor DepthStep(IBackend backend, MagentaDepthformerSession session, Tensor input)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        MagentaDepthformerConfig c = Config;
        if (session.Depth.Steps >= c.Codebooks)
            throw new InvalidOperationException($"A frame has {c.Codebooks} depth steps; call BeginDepth for the next frame.");
        Tensor x = new(new TensorShape(1, c.Depth.Width), DType.F32);
        try
        {
            backend.Linear(x, input, _depthAdapter, null);
            using (RotaryStep step = new(c.Depth, session.Depth.Steps, c.RopeWavelength))
            {
                for (int layer = 0; layer < c.Depth.Layers; layer++)
                {
                    x = Replace(x, _depthAttention[layer].SelfStep(backend, x, session.Depth, layer, step.Cos, step.Sin));
                    x = Replace(x, _depthFeedForward[layer].Forward(backend, x));
                }
            }
            session.Depth.Advance();
            return FinalNorm(backend, x, _depthNormScale, _depthNormBias);
        }
        finally
        {
            x.Dispose();
        }
    }

    /// <summary>Capped logits of a depth hidden state: codebook <paramref name="codebook"/>'s own
    /// <see cref="MagentaDepthformerConfig.CodebookSize"/> ids <c>[1, codebookSize]</c>, or every output id
    /// <c>[1, outputVocab]</c> when it is null. Only the window's rows of the output projection are computed.</summary>
    public Tensor Logits(IBackend backend, Tensor hidden, int? codebook)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        MagentaDepthformerConfig c = Config;
        if (codebook is int q)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(q);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(q, c.Codebooks);
        }
        Tensor logits = new(new TensorShape(1, codebook.HasValue ? c.CodebookSize : c.OutputVocab), DType.F32);
        try
        {
            if (codebook is int index)
                backend.LinearWeightRows(logits, hidden, _logitsWeight, _logitsBias, c.CodebookStart(index), c.CodebookSize);
            else
                backend.Linear(logits, hidden, _logitsWeight, _logitsBias);
            backend.Scale(logits, logits, 1f / c.LogitCap);
            backend.Tanh(logits, logits);
            backend.Scale(logits, logits, c.LogitCap);
            return logits;
        }
        catch
        {
            logits.Dispose();
            throw;
        }
    }

    /// <summary>The depth input for output id <paramref name="id"/>: its embedding scaled by √(temporal width), <c>[1, width]</c>.</summary>
    public Tensor EmbedId(int id)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int width = Config.Temporal.Width;
        float scale = (float)Math.Sqrt(width);
        Tensor embedded = new(new TensorShape(1, width), DType.F32);
        try
        {
            Span<float> destination = embedded.AsSpan<float>();
            ReadOnlySpan<float> row = Row(_decoderTable.AsReadOnlySpan<float>(), id, width);
            for (int i = 0; i < width; i++) destination[i] = row[i] * scale;
            return embedded;
        }
        catch
        {
            embedded.Dispose();
            throw;
        }
    }

    /// <summary>Frees the converted weights and closes the checkpoint.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (Tensor t in _owned) t.Dispose();
        _owned.Clear();
        _file?.Dispose();
    }

    private ReadOnlySpan<float> Row(ReadOnlySpan<float> table, int id, int width)
    {
        if ((uint)id >= (uint)Config.OutputVocab) throw new ArgumentOutOfRangeException(nameof(id), id, "Not an output id.");
        return table.Slice(id * width, width);
    }

    private static void AddRow(ReadOnlySpan<float> table, int row, Span<float> destination)
    {
        ReadOnlySpan<float> values = table.Slice(row * destination.Length, destination.Length);
        for (int i = 0; i < destination.Length; i++) destination[i] += values[i];
    }

    private Tensor FinalNorm(IBackend backend, Tensor input, Tensor scale, Tensor bias)
    {
        Tensor output = new(input.Shape, DType.F32);
        try
        {
            backend.LayerNorm(output, input, scale, bias, Config.NormEpsilon);
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }

    private static Tensor Replace(Tensor previous, Tensor next)
    {
        previous.Dispose();
        return next;
    }

    private static T[] Build<T>(int count, Func<int, T> make)
    {
        T[] items = new T[count];
        for (int i = 0; i < count; i++) items[i] = make(i);
        return items;
    }

    /// <summary>The rotary tables of one stack at one position, freed after the step.</summary>
    private sealed class RotaryStep : IDisposable
    {
        public RotaryStep(MagentaStackSpec spec, long position, float wavelength)
        {
            (Cos, Sin) = SinglePrecisionRope.At(spec.HeadDim, checked((int)position), wavelength);
        }

        public Tensor Cos { get; }

        public Tensor Sin { get; }

        public void Dispose()
        {
            Cos.Dispose();
            Sin.Dispose();
        }
    }
}
