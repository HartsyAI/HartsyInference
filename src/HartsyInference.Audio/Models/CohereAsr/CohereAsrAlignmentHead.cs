using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>The two alignment heads that read the encoder's intermediate layers (before its final norm): the word timestamp head, a 1x1 convolution to the
/// alignment vocabulary that gives CTC log-probabilities per encoder frame, and the word boundary head, which turns the states of a later layer plus the
/// log-mel features into a start score and an end score per 10 ms spectrogram frame.
///
/// <para>Both run on the backend with the encoder: the CTC head is a linear layer, the boundary head a linear layer, a width-5 convolution over the mel
/// features, four blocks of group norm, a dilated convolution, exact GELU and a pointwise convolution, and a 1x1 classifier. Only the repeat of each encoder frame
/// over its 8 spectrogram frames (plus the learned sub-frame offset) and the CTC log-softmax run on the host.</para></summary>
public sealed class CohereAsrAlignmentHead : IDisposable
{
    private const float GroupNormEps = 1e-5f;
    private const int MelKernel = 5;

    private readonly CohereAsrConfig _config;
    private readonly Tensor _ctcWeight;
    private readonly Tensor _ctcBias;
    private readonly List<Tensor> _owned = [];
    private readonly Tensor _encoderProjection;       // [width, encoderDim]
    private readonly Tensor _encoderProjectionBias;   // [width]
    private readonly float[] _subframe;               // [factor, width]
    private readonly Tensor _melProjection;           // [width, melBins, 5]
    private readonly Tensor _melProjectionBias;
    private readonly BoundaryBlock[] _blocks;
    private readonly Tensor _classifier;              // [2, width, 1]
    private readonly Tensor _classifierBias;
    private int _disposed;

    private sealed record BoundaryBlock(Tensor NormWeight, Tensor NormBias, Tensor Conv, Tensor ConvBias, Tensor Pointwise, Tensor PointwiseBias, int Dilation);

    /// <summary>Binds the heads to the checkpoint, naming the first tensor that is missing or mis-shaped.</summary>
    public CohereAsrAlignmentHead(CohereAsrConfig config, IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        _config = config;
        const string Family = "Cohere Transcribe alignment head";
        int width = config.BoundaryDim;
        int kernel = config.BoundaryKernel;
        string ctc = $"aux_ctc.heads.{config.WordTimestampLayer}.net.1";
        const string head = "aux_ctc.boundary_head";
        try
        {
            Tensor Weight(string key, params long[] shape) => CheckpointTensors.RequireF32(weights, Family, key, _owned, shape);

            Tensor ctcWeight = CheckpointTensors.Require(weights, Family, $"{ctc}.weight", config.AlignmentVocabSize, config.EncoderDim, 1);
            _ctcWeight = ctcWeight.Reshape(new TensorShape(config.AlignmentVocabSize, config.EncoderDim));
            _ctcBias = Weight($"{ctc}.bias", config.AlignmentVocabSize);
            _encoderProjection = Weight($"{head}.enc_proj.weight", width, config.EncoderDim);
            _encoderProjectionBias = Weight($"{head}.enc_proj.bias", width);
            _subframe = Weight($"{head}.sub", config.SubsamplingFactor, width).AsReadOnlySpan<float>().ToArray();
            _melProjection = Weight($"{head}.mel_proj.weight", width, config.MelBins, MelKernel);
            _melProjectionBias = Weight($"{head}.mel_proj.bias", width);
            _blocks = new BoundaryBlock[config.BoundaryDilations.Count];
            for (int i = 0; i < _blocks.Length; i++)
            {
                string p = $"{head}.blocks.{i}";
                _blocks[i] = new BoundaryBlock(Weight($"{p}.norm.weight", width), Weight($"{p}.norm.bias", width), Weight($"{p}.conv.weight", width, width, kernel),
                    Weight($"{p}.conv.bias", width), Weight($"{p}.pw.weight", width, width, 1), Weight($"{p}.pw.bias", width), config.BoundaryDilations[i]);
            }
            _classifier = Weight($"{head}.out.weight", 2, width, 1);
            _classifierBias = Weight($"{head}.out.bias", 2);
        }
        catch
        {
            // A later tensor that is missing must not leak the widened copies made before it.
            foreach (Tensor tensor in _owned)
            {
                tensor.Dispose();
            }
            throw;
        }
    }

    /// <summary>Every weight of both heads, for the backend to keep resident; the model loads them for a timed request only.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        yield return _ctcWeight;
        yield return _ctcBias;
        yield return _encoderProjection;
        yield return _encoderProjectionBias;
        yield return _melProjection;
        yield return _melProjectionBias;
        foreach (BoundaryBlock block in _blocks)
        {
            yield return block.NormWeight;
            yield return block.NormBias;
            yield return block.Conv;
            yield return block.ConvBias;
            yield return block.Pointwise;
            yield return block.PointwiseBias;
        }
        yield return _classifier;
        yield return _classifierBias;
    }

    /// <summary>CTC log-probabilities of every encoder frame: <paramref name="states"/> (<c>[frames, encoderDim]</c>, the output of encoder layer
    /// <see cref="CohereAsrConfig.WordTimestampLayer"/>) through the head, then a log-softmax over the alignment vocabulary. Row-major <c>[frames, classes]</c>.</summary>
    public float[] CtcLogProbabilities(IBackend backend, Tensor states)
    {
        ArgumentNullException.ThrowIfNull(backend);
        int frames = (int)states.Shape[0];
        int classes = _config.AlignmentVocabSize;
        using Tensor logits = new(new TensorShape(frames, classes), DType.F32);
        backend.Linear(logits, states, _ctcWeight, _ctcBias);
        float[] result = logits.AsReadOnlySpan<float>().ToArray();
        Parallel.For(0, frames, row => LogSoftmax(result.AsSpan(row * classes, classes)));
        return result;
    }

    /// <summary>The boundary head's raw scores, <c>[frames, 2]</c> (a word starts here, a word ends here), for the first <paramref name="mel"/> frames.</summary>
    /// <param name="states">Output of encoder layer <see cref="CohereAsrConfig.WordBoundaryLayer"/>, <c>[encoderFrames, encoderDim]</c>.</param>
    /// <param name="mel">The standardized log-mel features the encoder read, <c>[frames, melBins]</c>.</param>
    public float[] BoundaryScores(IBackend backend, Tensor states, Tensor mel)
    {
        ArgumentNullException.ThrowIfNull(backend);
        int width = _config.BoundaryDim;
        int frames = (int)mel.Shape[0];
        int encoderFrames = (int)states.Shape[0];
        int factor = _config.SubsamplingFactor;
        TensorShape channelsFirst(int channels) => new(1, channels, frames);

        // x[c][t]: the encoder state projected to the head's width, one copy per spectrogram frame of its 8, plus a learned offset per sub-frame,
        // zero where the encoder has fewer frames than the clip.
        using Tensor projected = new(new TensorShape(encoderFrames, width), DType.F32);
        backend.Linear(projected, states, _encoderProjection, _encoderProjectionBias);
        ReadOnlySpan<float> projectedValues = projected.AsReadOnlySpan<float>();
        Tensor x = new(channelsFirst(width), DType.F32);
        try
        {
            Span<float> xValues = x.AsSpan<float>();
            xValues.Clear();
            for (int t = 0; t < frames; t++)
            {
                int frame = t / factor;
                if (frame >= encoderFrames)
                {
                    continue;
                }
                int sub = t % factor;
                for (int c = 0; c < width; c++)
                {
                    xValues[c * frames + t] = projectedValues[frame * width + c] + _subframe[sub * width + c];
                }
            }

            // The mel features through a width-5 convolution, added.
            using Tensor melChannels = new(channelsFirst(_config.MelBins), DType.F32);
            Span<float> melValues = melChannels.AsSpan<float>();
            ReadOnlySpan<float> features = mel.AsReadOnlySpan<float>();
            for (int t = 0; t < frames; t++)
            {
                for (int m = 0; m < _config.MelBins; m++)
                {
                    melValues[m * frames + t] = features[t * _config.MelBins + m];
                }
            }
            using (Tensor melOut = new(channelsFirst(width), DType.F32))
            {
                backend.Conv1d(melOut, melChannels, _melProjection, _melProjectionBias, stride: 1, padLeft: MelKernel / 2, padRight: MelKernel / 2, dilation: 1, groups: 1);
                x = Residual(backend, x, melOut);
            }

            foreach (BoundaryBlock block in _blocks)
            {
                using Tensor normed = new(channelsFirst(width), DType.F32);
                backend.GroupNorm(normed, x, block.NormWeight, block.NormBias, groups: 1, GroupNormEps);
                using Tensor convolved = new(channelsFirst(width), DType.F32);
                int pad = block.Dilation * (_config.BoundaryKernel / 2);
                backend.Conv1d(convolved, normed, block.Conv, block.ConvBias, stride: 1, padLeft: pad, padRight: pad, dilation: block.Dilation, groups: 1);
                using Tensor activated = new(channelsFirst(width), DType.F32);
                backend.GeluErf(activated, convolved);
                using Tensor pointwise = new(channelsFirst(width), DType.F32);
                backend.Conv1d(pointwise, activated, block.Pointwise, block.PointwiseBias, stride: 1, padLeft: 0, padRight: 0, dilation: 1, groups: 1);
                x = Residual(backend, x, pointwise);
            }

            using Tensor classes = new(channelsFirst(2), DType.F32);
            backend.Conv1d(classes, x, _classifier, _classifierBias, stride: 1, padLeft: 0, padRight: 0, dilation: 1, groups: 1);
            ReadOnlySpan<float> raw = classes.AsReadOnlySpan<float>();
            float[] scores = new float[frames * 2];
            for (int t = 0; t < frames; t++)
            {
                scores[t * 2] = raw[t];
                scores[t * 2 + 1] = raw[frames + t];
            }
            return scores;
        }
        finally
        {
            x.Dispose();
        }
    }

    /// <summary><paramref name="x"/> plus <paramref name="delta"/> as a new tensor; <paramref name="x"/> is disposed.</summary>
    private static Tensor Residual(IBackend backend, Tensor x, Tensor delta)
    {
        Tensor sum = new(x.Shape, DType.F32);
        try
        {
            backend.Add(sum, x, delta);
        }
        catch
        {
            sum.Dispose();
            throw;
        }
        x.Dispose();
        return sum;
    }

    private static void LogSoftmax(Span<float> row)
    {
        float max = float.NegativeInfinity;
        foreach (float v in row)
        {
            max = MathF.Max(max, v);
        }
        double sum = 0;
        foreach (float v in row)
        {
            sum += Math.Exp(v - max);
        }
        float log = max + (float)Math.Log(sum);
        for (int i = 0; i < row.Length; i++)
        {
            row[i] -= log;
        }
    }

    /// <summary>Frees the widened copies.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        foreach (Tensor tensor in _owned)
        {
            tensor.Dispose();
        }
        _owned.Clear();
    }
}
