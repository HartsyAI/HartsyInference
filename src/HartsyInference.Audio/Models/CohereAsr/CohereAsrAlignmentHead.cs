using System.Numerics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>The two alignment heads that read the encoder's intermediate layers (before its final norm): the word timestamp head, a 1x1 convolution to the
/// alignment vocabulary that gives CTC log-probabilities per encoder frame, and the word boundary head, which turns the states of a later layer plus the
/// log-mel features into a start score and an end score per 10 ms spectrogram frame.
///
/// <para>The CTC head is one matrix product, so it runs on the backend with the encoder. The boundary head is four small dilated convolutions over about
/// 3500 frames of 256 channels; it runs on the host, parallel over output channels and vectorised over time, because the engine has no 1-D dilated
/// convolution or per-clip group norm and a clip's worth of it takes well under a second.</para></summary>
public sealed class CohereAsrAlignmentHead : IDisposable
{
    private const float GroupNormEps = 1e-5f;

    private readonly CohereAsrConfig _config;
    private readonly Tensor _ctcWeight;
    private readonly Tensor _ctcBias;
    private readonly List<Tensor> _owned = [];
    private readonly float[] _encoderProjection;   // [width, encoderDim]
    private readonly float[] _encoderProjectionBias; // [width]
    private readonly float[] _subframe;            // [factor, width]
    private readonly float[] _melProjection;       // [width, melBins, 5]
    private readonly float[] _melProjectionBias;
    private readonly BoundaryBlock[] _blocks;
    private readonly float[] _classifier;          // [2, width]
    private readonly float[] _classifierBias;
    private int _disposed;

    private sealed record BoundaryBlock(float[] NormWeight, float[] NormBias, float[] Conv, float[] ConvBias, float[] Pointwise, float[] PointwiseBias, int Dilation);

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

        Tensor ctcWeight = CheckpointTensors.Require(weights, Family, $"{ctc}.weight", config.AlignmentVocabSize, config.EncoderDim, 1);
        _ctcWeight = ctcWeight.Reshape(new TensorShape(config.AlignmentVocabSize, config.EncoderDim));
        _ctcBias = CheckpointTensors.RequireF32(weights, Family, $"{ctc}.bias", _owned, config.AlignmentVocabSize);

        float[] Host(string key, params long[] shape) => CheckpointTensors.RequireF32(weights, Family, key, _owned, shape).AsReadOnlySpan<float>().ToArray();
        const string head = "aux_ctc.boundary_head";
        _encoderProjection = Host($"{head}.enc_proj.weight", width, config.EncoderDim);
        _encoderProjectionBias = Host($"{head}.enc_proj.bias", width);
        _subframe = Host($"{head}.sub", config.SubsamplingFactor, width);
        _melProjection = Host($"{head}.mel_proj.weight", width, config.MelBins, 5);
        _melProjectionBias = Host($"{head}.mel_proj.bias", width);
        _blocks = new BoundaryBlock[config.BoundaryDilations.Count];
        for (int i = 0; i < _blocks.Length; i++)
        {
            string p = $"{head}.blocks.{i}";
            _blocks[i] = new BoundaryBlock(Host($"{p}.norm.weight", width), Host($"{p}.norm.bias", width), Host($"{p}.conv.weight", width, width, kernel),
                Host($"{p}.conv.bias", width), Host($"{p}.pw.weight", width, width, 1), Host($"{p}.pw.bias", width), config.BoundaryDilations[i]);
        }
        _classifier = Host($"{head}.out.weight", 2, width, 1);
        _classifierBias = Host($"{head}.out.bias", 2);
    }

    /// <summary>The CTC head's matrix, for the backend to keep resident.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => [_ctcWeight, _ctcBias];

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

    /// <summary>The boundary head's raw scores, <c>[frames, 2]</c> (a word starts here, a word ends here), for the first <paramref name="frames"/> spectrogram frames.</summary>
    /// <param name="states">Output of encoder layer <see cref="CohereAsrConfig.WordBoundaryLayer"/>, <c>[encoderFrames, encoderDim]</c>.</param>
    /// <param name="mel">The standardized log-mel features the encoder read, <c>[frames, melBins]</c>.</param>
    public float[] BoundaryScores(Tensor states, Tensor mel)
    {
        int width = _config.BoundaryDim;
        int frames = (int)mel.Shape[0];
        int encoderFrames = (int)states.Shape[0];
        int factor = _config.SubsamplingFactor;
        float[] hidden = states.AsReadOnlySpan<float>().ToArray();
        ReadOnlySpan<float> features = mel.AsReadOnlySpan<float>();

        // x[c][t]: the encoder state projected to the head's width, one copy per spectrogram frame of its 8, plus a learned offset per sub-frame,
        // padded with zeros if the encoder has fewer frames than the clip, then the mel features through a width-5 convolution.
        float[] x = new float[width * frames];
        float[] projected = new float[encoderFrames * width];
        Parallel.For(0, encoderFrames, frame =>
        {
            ReadOnlySpan<float> row = hidden.AsSpan(frame * _config.EncoderDim, _config.EncoderDim);
            for (int c = 0; c < width; c++)
            {
                projected[frame * width + c] = _encoderProjectionBias[c] + Dot(_encoderProjection.AsSpan(c * _config.EncoderDim, _config.EncoderDim), row);
            }
        });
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
                x[c * frames + t] = projected[frame * width + c] + _subframe[sub * width + c];
            }
        }

        float[] melChannels = new float[_config.MelBins * frames];
        for (int t = 0; t < frames; t++)
        {
            for (int m = 0; m < _config.MelBins; m++)
            {
                melChannels[m * frames + t] = features[t * _config.MelBins + m];
            }
        }
        float[] melOut = Convolve(melChannels, _config.MelBins, frames, _melProjection, _melProjectionBias, width, 5, 1);
        for (int i = 0; i < x.Length; i++)
        {
            x[i] += melOut[i];
        }

        foreach (BoundaryBlock block in _blocks)
        {
            float[] y = GroupNorm(x, width, frames, block.NormWeight, block.NormBias);
            y = Convolve(y, width, frames, block.Conv, block.ConvBias, width, _config.BoundaryKernel, block.Dilation);
            Parallel.For(0, width, c =>
            {
                Span<float> channel = y.AsSpan(c * frames, frames);
                for (int t = 0; t < channel.Length; t++)
                {
                    channel[t] = Gelu(channel[t]);
                }
            });
            y = Convolve(y, width, frames, block.Pointwise, block.PointwiseBias, width, 1, 1);
            for (int i = 0; i < x.Length; i++)
            {
                x[i] += y[i];
            }
        }

        float[] scores = new float[frames * 2];
        for (int t = 0; t < frames; t++)
        {
            for (int o = 0; o < 2; o++)
            {
                float sum = _classifierBias[o];
                for (int c = 0; c < width; c++)
                {
                    sum += _classifier[o * width + c] * x[c * frames + t];
                }
                scores[t * 2 + o] = sum;
            }
        }
        return scores;
    }

    /// <summary>A 1-D convolution over time, "same" zero padding for the given dilation: <c>input[inChannels, length]</c> to <c>[outChannels, length]</c>,
    /// weights <c>[outChannels, inChannels, kernel]</c>.</summary>
    private static float[] Convolve(float[] input, int inChannels, int length, float[] weight, float[] bias, int outChannels, int kernel, int dilation)
    {
        float[] output = new float[outChannels * length];
        int pad = dilation * (kernel / 2);
        Parallel.For(0, outChannels, o =>
        {
            Span<float> row = output.AsSpan(o * length, length);
            row.Fill(bias[o]);
            for (int i = 0; i < inChannels; i++)
            {
                ReadOnlySpan<float> source = input.AsSpan(i * length, length);
                for (int k = 0; k < kernel; k++)
                {
                    float w = weight[(o * inChannels + i) * kernel + k];
                    int shift = k * dilation - pad;      // output t reads input t + shift
                    int from = Math.Max(0, -shift);
                    int to = Math.Min(length, length - shift);
                    if (to > from)
                    {
                        AddScaled(row.Slice(from, to - from), source.Slice(from + shift, to - from), w);
                    }
                }
            }
        });
        return output;
    }

    /// <summary><c>GroupNorm(1, channels)</c> over one clip: mean and biased variance over every channel and frame, then a per-channel scale and shift.</summary>
    private static float[] GroupNorm(float[] x, int channels, int length, float[] weight, float[] bias)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++)
        {
            sum += x[i];
        }
        double mean = sum / x.Length;
        double squares = 0;
        for (int i = 0; i < x.Length; i++)
        {
            double d = x[i] - mean;
            squares += d * d;
        }
        float scale = (float)(1.0 / Math.Sqrt(squares / x.Length + GroupNormEps));
        float center = (float)mean;
        float[] result = new float[x.Length];
        for (int c = 0; c < channels; c++)
        {
            float w = weight[c] * scale;
            float b = bias[c];
            for (int t = 0; t < length; t++)
            {
                result[c * length + t] = (x[c * length + t] - center) * w + b;
            }
        }
        return result;
    }

    private static float Gelu(float x) => 0.5f * x * (1f + (float)Erf(x * 0.70710678118654752));

    /// <summary>The error function to double precision accuracy enough for float32 GELU (Abramowitz-Stegun 7.1.26 is too coarse; this is the W. J. Cody-style
    /// rational form via a series and a continued fraction).</summary>
    private static double Erf(double x)
    {
        double ax = Math.Abs(x);
        double result;
        if (ax < 2.5)
        {
            // Maclaurin series: converges fast enough below 2.5 for double precision.
            double term = ax;
            double sum = ax;
            double x2 = ax * ax;
            for (int n = 1; n < 80; n++)
            {
                term *= -x2 / n;
                double add = term / (2 * n + 1);
                sum += add;
                if (Math.Abs(add) < 1e-17 * Math.Abs(sum))
                {
                    break;
                }
            }
            result = 2.0 / Math.Sqrt(Math.PI) * sum;
        }
        else
        {
            // Continued fraction for erfc.
            double f = 0;
            for (int k = 60; k >= 1; k--)
            {
                f = k / 2.0 / (ax + f);
            }
            result = 1.0 - Math.Exp(-ax * ax) / Math.Sqrt(Math.PI) / (ax + f);
        }
        return x < 0 ? -result : result;
    }

    private static void AddScaled(Span<float> target, ReadOnlySpan<float> source, float scale)
    {
        int i = 0;
        int lanes = Vector<float>.Count;
        Vector<float> factor = new(scale);
        for (; i <= target.Length - lanes; i += lanes)
        {
            (new Vector<float>(target.Slice(i, lanes)) + new Vector<float>(source.Slice(i, lanes)) * factor).CopyTo(target.Slice(i, lanes));
        }
        for (; i < target.Length; i++)
        {
            target[i] += source[i] * scale;
        }
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int i = 0;
        int lanes = Vector<float>.Count;
        Vector<float> acc = Vector<float>.Zero;
        for (; i <= a.Length - lanes; i += lanes)
        {
            acc += new Vector<float>(a.Slice(i, lanes)) * new Vector<float>(b.Slice(i, lanes));
        }
        float sum = Vector.Sum(acc);
        for (; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }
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
