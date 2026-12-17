using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Watermark.SilentCipher;

/// <summary>SilentCipher's one building block: <c>BatchNorm2d(Conv2d(x) · sigmoid(Conv2d_gate(x)))</c>.
/// <para><b>The batch norm runs on the statistics of the clip being processed, not on the stored running statistics.</b> The upstream never calls
/// <c>eval()</c> on its networks (<c>server.py</c> builds them and loads the state dicts, nothing more), so every layer normalises each channel with the mean and
/// biased variance of its own input over all rows and frames of the clip, with ε = 1e-5, and learned γ and β. That is reproduced here because it decides what the
/// networks compute: the stored running statistics give a different output (relative error about 1.3 against the upstream), and a mark made without it would not be
/// read by the upstream decoder. It also means a layer needs the whole clip before it can normalise, so the clip is processed layer by layer.</para></summary>
internal sealed class SilentCipherLayer
{
    private const float BatchNormEps = 1e-5f;

    private readonly Tensor _convW, _convB, _gateW, _gateB;
    private readonly float[] _gamma, _beta;
    private readonly int _pad;

    private SilentCipherLayer(Tensor convW, Tensor convB, Tensor gateW, Tensor gateB, float[] gamma, float[] beta, int inC, int outC, int pad)
    {
        (_convW, _convB, _gateW, _gateB, _gamma, _beta) = (convW, convB, gateW, gateB, gamma, beta);
        InChannels = inC;
        OutChannels = outC;
        _pad = pad;
    }

    public int InChannels { get; }

    public int OutChannels { get; }

    /// <summary>Reads the layer stored under <paramref name="prefix"/> (<c>conv</c>, <c>gate</c> and <c>bn</c> parameters; the running statistics are not used).</summary>
    public static SilentCipherLayer Load(IReadOnlyDictionary<string, Tensor> w, string prefix)
    {
        Tensor convW = F32(w, $"{prefix}.conv.weight");
        Tensor gateW = F32(w, $"{prefix}.gate.weight");
        int outC = (int)convW.Shape[0], inC = (int)convW.Shape[1], k = (int)convW.Shape[2];
        if (convW.Shape.Rank != 4 || k != (int)convW.Shape[3] || (k != 1 && k != 3) || !SameShape(convW, gateW))
            throw new InvalidDataException($"SilentCipher layer '{prefix}' has conv {convW.Shape} and gate {gateW.Shape}; expected equal 1×1 or 3×3 kernels.");

        return new SilentCipherLayer(convW, F32(w, $"{prefix}.conv.bias"), gateW, F32(w, $"{prefix}.gate.bias"),
            F32(w, $"{prefix}.bn.weight").AsReadOnlySpan<float>().ToArray(), F32(w, $"{prefix}.bn.bias").AsReadOnlySpan<float>().ToArray(), inC, outC, k / 2);
    }

    /// <summary>Runs the layer on <paramref name="x"/> of shape <c>[1, in, H, W]</c>; the result is <c>[1, out, H, W]</c>.</summary>
    /// <param name="tileColumns">Columns (frames) the convolutions take at a time; only memory depends on it.</param>
    public static double TmpConv, TmpAct, TmpNorm; public static int TmpConvCalls;
    public Tensor Forward(IBackend backend, Tensor x, int tileColumns)
    {
        System.Diagnostics.Stopwatch sw = System.Diagnostics.Stopwatch.StartNew();
        Tensor conv = Convolve(backend, x, _convW, _convB, OutChannels, _pad, tileColumns);
        using (Tensor gate = Convolve(backend, x, _gateW, _gateB, OutChannels, _pad, tileColumns))
        {
            TmpConv += sw.Elapsed.TotalSeconds; sw.Restart();
            backend.Sigmoid(gate, gate);
            backend.Mul(conv, conv, gate);
            TmpAct += sw.Elapsed.TotalSeconds; sw.Restart();
        }

        Normalize(conv, _gamma, _beta);
        TmpNorm += sw.Elapsed.TotalSeconds;
        return conv;
    }

    /// <summary>Per-channel batch normalisation in place: <c>(x − mean) / √(var + ε) · γ + β</c> with the biased variance over rows and frames.</summary>
    internal static unsafe void Normalize(Tensor x, float[] gamma, float[] beta)
    {
        int channels = (int)x.Shape[1];
        long plane = x.Shape[2] * x.Shape[3];
        float* data = (float*)x.DataPointer;
        Parallel.For(0, channels, c =>
        {
            float* p = data + c * plane;
            double sum = 0;
            for (long i = 0; i < plane; i++) sum += p[i];
            double mean = sum / plane;
            double squares = 0;
            for (long i = 0; i < plane; i++)
            {
                double d = p[i] - mean;
                squares += d * d;
            }

            float scale = (float)(gamma[c] / Math.Sqrt(squares / plane + BatchNormEps));
            float shift = (float)(beta[c] - mean * scale);
            for (long i = 0; i < plane; i++) p[i] = p[i] * scale + shift;
        });
    }

    /// <summary>A stride-1 convolution of <paramref name="x"/> <c>[1, C, H, W]</c> with zero padding <paramref name="pad"/>, a few output columns at a time. Each tile
    /// takes the neighbouring columns it needs from <paramref name="x"/> itself, so the result is the one a single convolution gives; only the working memory shrinks.</summary>
    internal static unsafe Tensor Convolve(IBackend backend, Tensor x, Tensor weight, Tensor bias, int outChannels, int pad, int tileColumns)
    {
        int inC = (int)x.Shape[1], h = (int)x.Shape[2], w = (int)x.Shape[3];
        Tensor output = new(new TensorShape(1, outChannels, h, w), DType.F32);
        int tile = Math.Max(1, tileColumns);
        if (w <= tile)
        {
            TmpConvCalls++;
            backend.Conv2D(output, x, weight, bias, 1, 1, pad, pad);
            return output;
        }

        float* src = (float*)x.DataPointer;
        float* dst = (float*)output.DataPointer;
        for (int start = 0; start < w; start += tile)
        {
            int end = Math.Min(w, start + tile);
            int lo = Math.Max(0, start - pad), hi = Math.Min(w, end + pad), tw = hi - lo;
            using Tensor slice = new(new TensorShape(1, inC, h, tw), DType.F32);
            using Tensor part = new(new TensorShape(1, outChannels, h, tw), DType.F32);
            float* s = (float*)slice.DataPointer;
            for (int c = 0; c < inC; c++)
                for (int r = 0; r < h; r++)
                    Buffer.MemoryCopy(src + ((long)c * h + r) * w + lo, s + ((long)c * h + r) * tw, tw * sizeof(float), tw * sizeof(float));

            TmpConvCalls++;
            backend.Conv2D(part, slice, weight, bias, 1, 1, pad, pad);
            float* p = (float*)part.DataPointer;
            int keep = end - start, skip = start - lo;
            for (int c = 0; c < outChannels; c++)
                for (int r = 0; r < h; r++)
                    Buffer.MemoryCopy(p + ((long)c * h + r) * tw + skip, dst + ((long)c * h + r) * w + start, keep * sizeof(float), keep * sizeof(float));
        }

        return output;
    }

    private static Tensor F32(IReadOnlyDictionary<string, Tensor> w, string key) =>
        w.TryGetValue(key, out Tensor? t) ? t.DType == DType.F32 ? t : throw new InvalidDataException($"SilentCipher weight '{key}' is {t.DType}, not F32.")
            : throw new InvalidDataException($"SilentCipher checkpoint has no '{key}'.");

    private static bool SameShape(Tensor a, Tensor b)
    {
        if (a.Shape.Rank != b.Shape.Rank) return false;
        for (int i = 0; i < a.Shape.Rank; i++)
            if (a.Shape[i] != b.Shape[i]) return false;
        return true;
    }
}

/// <summary>Layers in a row, read from a checkpoint whose keys are <c>[module.]main.{index}.…</c>.</summary>
internal sealed class SilentCipherStack
{
    private readonly SilentCipherLayer[] _layers;

    private SilentCipherStack(SilentCipherLayer[] layers) => _layers = layers;

    public int Count => _layers.Length;

    public int OutChannels => _layers[^1].OutChannels;

    /// <summary>Loads the layers found under <c>{prefix}main.{i}</c> for the indices <paramref name="indices"/> in order. <paramref name="prefix"/> is
    /// <c>module.</c> for the data-parallel checkpoints the upstream trained.</summary>
    public static SilentCipherStack Load(IReadOnlyDictionary<string, Tensor> w, string prefix, IEnumerable<int> indices) =>
        new([.. indices.Select(i => SilentCipherLayer.Load(w, $"{prefix}main.{i}"))]);

    /// <summary>The indices <c>main.{i}.conv.weight</c> a checkpoint holds, ascending.</summary>
    public static int[] FindIndices(IReadOnlyDictionary<string, Tensor> w, string prefix) =>
        [.. w.Keys
            .Where(k => k.StartsWith($"{prefix}main.", StringComparison.Ordinal) && k.EndsWith(".conv.weight", StringComparison.Ordinal))
            .Select(k => int.Parse(k.AsSpan($"{prefix}main.".Length, k.Length - $"{prefix}main.".Length - ".conv.weight".Length)))
            .Order()];

    public Tensor Forward(IBackend backend, Tensor x, int tileColumns)
    {
        Tensor current = x;
        foreach (SilentCipherLayer layer in _layers)
        {
            Tensor next = layer.Forward(backend, current, tileColumns);
            if (!ReferenceEquals(current, x)) current.Dispose();
            current = next;
        }

        return current;
    }
}
