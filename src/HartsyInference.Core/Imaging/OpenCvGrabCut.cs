// Transcribed and modified from OpenCV 4.10.0 (Apache-2.0 and the Intel licence header); see NOTICE in this folder.
using System.Runtime.CompilerServices;

namespace HartsyInference.Core.Imaging;

/// <summary><c>cv::grabCut</c> in <c>GC_INIT_WITH_MASK</c> mode, transcribed from <c>imgproc/src/grabcut.cpp</c> @ 4.10.0: two
/// 5-component full-covariance GMMs initialised by <see cref="OpenCvKMeans"/> (k-means++, 10 iterations), gamma 50, lambda 450,
/// beta from the mean squared 8-neighbour colour difference, and the min cut of <see cref="OpenCvMaxFlowGraph"/>. Every float and
/// double step follows the original, and the random draws come from the caller's <see cref="OpenCvRng"/>, so a caller that
/// seeds it like <c>cv::setRNGSeed</c> reproduces OpenCV's masks.</summary>
public static class OpenCvGrabCut
{
    /// <summary>Certain background (<c>GC_BGD</c>).</summary>
    public const byte Background = 0;

    /// <summary>Certain foreground (<c>GC_FGD</c>).</summary>
    public const byte Foreground = 1;

    /// <summary>Probable background (<c>GC_PR_BGD</c>).</summary>
    public const byte ProbableBackground = 2;

    /// <summary>Probable foreground (<c>GC_PR_FGD</c>).</summary>
    public const byte ProbableForeground = 3;

    /// <summary>Doubles in one model array, OpenCV's layout: 5 weights, 5 x 3 means, 5 x 9 covariances.</summary>
    public const int ModelLength = Gmm.Components * 13;

    private const double Gamma = 50;
    private const double Lambda = 9 * Gamma;
    private const int KMeansIterations = 10;

    // std::numeric_limits<double>::epsilon(); double.Epsilon is the smallest subnormal instead.
    private const double DoubleEpsilon = 2.220446049250313e-16;

    /// <summary>Refines <paramref name="mask"/> (values 0-3, <paramref name="width"/> x <paramref name="height"/>) in place over
    /// <paramref name="image"/>, 3 interleaved 8-bit channels in the order the caller wants OpenCV to see (the release passes BGR).
    /// Probable pixels become probable foreground or background; certain ones are kept. Returns false, leaving the mask in an
    /// unspecified state, where OpenCV throws (no background or no foreground sample, a singular colour model, a non-finite cut).
    /// <paramref name="backgroundModel"/> and <paramref name="foregroundModel"/>, when not empty, receive the models
    /// (<see cref="ModelLength"/> doubles each) as OpenCV leaves them.</summary>
    public static bool Segment(ReadOnlySpan<byte> image, int width, int height, Span<byte> mask, int iterations, OpenCvRng rng,
        Span<double> backgroundModel = default, Span<double> foregroundModel = default)
    {
        ArgumentNullException.ThrowIfNull(rng);
        if (width < 1 || height < 1 || image.Length != (long)width * height * 3 || mask.Length != width * height)
            throw new ArgumentException($"GrabCut needs a {width}x{height} 3-channel image and a mask of the same size.");
        foreach (byte value in mask)
        {
            if (value > ProbableForeground)
                throw new ArgumentException("Mask values must be GC_BGD, GC_FGD, GC_PR_BGD or GC_PR_FGD.", nameof(mask));
        }
        Gmm background = new(), foreground = new();
        if (!InitGmms(image, mask, rng, background, foreground))
            return false;
        if (iterations > 0)
        {
            double beta = Beta(image, width, height);
            double[] left = new double[mask.Length], upLeft = new double[mask.Length];
            double[] up = new double[mask.Length], upRight = new double[mask.Length];
            NeighbourWeights(image, width, height, beta, left, upLeft, up, upRight);
            int[] components = new int[mask.Length];
            OpenCvMaxFlowGraph graph = new();
            for (int i = 0; i < iterations; i++)
            {
                AssignComponents(image, mask, background, foreground, components);
                if (!LearnGmms(image, mask, components, background, foreground))
                    return false;
                if (!BuildGraph(image, width, height, mask, background, foreground, left, upLeft, up, upRight, graph) || !graph.MaxFlow())
                    return false;
                for (int p = 0; p < mask.Length; p++)
                {
                    if (mask[p] is ProbableBackground or ProbableForeground)
                        mask[p] = graph.InSourceSegment(p) ? ProbableForeground : ProbableBackground;
                }
            }
        }
        if (!backgroundModel.IsEmpty)
            background.CopyModel(backgroundModel);
        if (!foregroundModel.IsEmpty)
            foreground.CopyModel(foregroundModel);
        return true;
    }

    /// <summary>beta = 1 / (2 * mean squared colour difference over the left, up-left, up and up-right neighbour pairs).</summary>
    public static double Beta(ReadOnlySpan<byte> image, int width, int height)
    {
        double beta = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int p = (y * width + x) * 3;
                if (x > 0)
                    beta += Diff2(image, p, p - 3);
                if (y > 0 && x > 0)
                    beta += Diff2(image, p, p - (width + 1) * 3);
                if (y > 0)
                    beta += Diff2(image, p, p - width * 3);
                if (y > 0 && x < width - 1)
                    beta += Diff2(image, p, p - (width - 1) * 3);
            }
        }
        if (beta <= DoubleEpsilon)
            return 0;
        return 1.0 / (2 * beta / (4L * width * height - 3L * width - 3L * height + 2));
    }

    private static void NeighbourWeights(ReadOnlySpan<byte> image, int width, int height, double beta, double[] left, double[] upLeft,
        double[] up, double[] upRight)
    {
        // OpenCV divides by std::sqrt(2.0f), the float square root.
        double gammaDivSqrt2 = Gamma / MathF.Sqrt(2.0f);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int i = y * width + x, p = i * 3;
                left[i] = x - 1 >= 0 ? Gamma * Math.Exp(-beta * Diff2(image, p, p - 3)) : 0;
                upLeft[i] = x - 1 >= 0 && y - 1 >= 0 ? gammaDivSqrt2 * Math.Exp(-beta * Diff2(image, p, p - (width + 1) * 3)) : 0;
                up[i] = y - 1 >= 0 ? Gamma * Math.Exp(-beta * Diff2(image, p, p - width * 3)) : 0;
                upRight[i] = x + 1 < width && y - 1 >= 0 ? gammaDivSqrt2 * Math.Exp(-beta * Diff2(image, p, p - (width - 1) * 3)) : 0;
            }
        }
    }

    private static double Diff2(ReadOnlySpan<byte> image, int a, int b)
    {
        double d0 = (double)image[a] - image[b], d1 = (double)image[a + 1] - image[b + 1], d2 = (double)image[a + 2] - image[b + 2];
        return d0 * d0 + d1 * d1 + d2 * d2;
    }

    private static bool InitGmms(ReadOnlySpan<byte> image, ReadOnlySpan<byte> mask, OpenCvRng rng, Gmm background, Gmm foreground)
    {
        int backgroundCount = 0;
        foreach (byte value in mask)
        {
            if (value is Background or ProbableBackground)
                backgroundCount++;
        }
        int foregroundCount = mask.Length - backgroundCount;
        if (backgroundCount == 0 || foregroundCount == 0)
            return false;
        float[] bgd = new float[backgroundCount * 3], fgd = new float[foregroundCount * 3];
        for (int p = 0, b = 0, f = 0; p < mask.Length; p++)
        {
            bool isBackground = mask[p] is Background or ProbableBackground;
            float[] target = isBackground ? bgd : fgd;
            int at = isBackground ? b++ * 3 : f++ * 3;
            target[at] = image[p * 3];
            target[at + 1] = image[p * 3 + 1];
            target[at + 2] = image[p * 3 + 2];
        }
        int[] bgdLabels = new int[backgroundCount], fgdLabels = new int[foregroundCount];
        OpenCvKMeans.Cluster(bgd, 3, Math.Min(Gmm.Components, backgroundCount), KMeansIterations, rng, bgdLabels,
            new float[Math.Min(Gmm.Components, backgroundCount) * 3]);
        OpenCvKMeans.Cluster(fgd, 3, Math.Min(Gmm.Components, foregroundCount), KMeansIterations, rng, fgdLabels,
            new float[Math.Min(Gmm.Components, foregroundCount) * 3]);
        background.InitLearning();
        for (int i = 0; i < backgroundCount; i++)
            background.AddSample(bgdLabels[i], bgd[i * 3], bgd[i * 3 + 1], bgd[i * 3 + 2]);
        if (!background.EndLearning())
            return false;
        foreground.InitLearning();
        for (int i = 0; i < foregroundCount; i++)
            foreground.AddSample(fgdLabels[i], fgd[i * 3], fgd[i * 3 + 1], fgd[i * 3 + 2]);
        return foreground.EndLearning();
    }

    private static void AssignComponents(ReadOnlySpan<byte> image, ReadOnlySpan<byte> mask, Gmm background, Gmm foreground, int[] components)
    {
        for (int p = 0; p < mask.Length; p++)
        {
            Gmm model = mask[p] is Background or ProbableBackground ? background : foreground;
            components[p] = model.WhichComponent(image[p * 3], image[p * 3 + 1], image[p * 3 + 2]);
        }
    }

    private static bool LearnGmms(ReadOnlySpan<byte> image, ReadOnlySpan<byte> mask, int[] components, Gmm background, Gmm foreground)
    {
        background.InitLearning();
        foreground.InitLearning();
        // OpenCV walks the image once per component; one pass gives the same sums, which are exact sums of integers.
        for (int p = 0; p < mask.Length; p++)
        {
            Gmm model = mask[p] is Background or ProbableBackground ? background : foreground;
            model.AddSample(components[p], image[p * 3], image[p * 3 + 1], image[p * 3 + 2]);
        }
        return background.EndLearning() && foreground.EndLearning();
    }

    private static bool BuildGraph(ReadOnlySpan<byte> image, int width, int height, ReadOnlySpan<byte> mask, Gmm background, Gmm foreground,
        double[] left, double[] upLeft, double[] up, double[] upRight, OpenCvMaxFlowGraph graph)
    {
        long edgePairs = 4L * width * height - 3L * (width + height) + 2;
        if (edgePairs > (int.MaxValue - 2) / 2)
            throw new ArgumentException($"A {width}x{height} GrabCut graph has more edges than an array holds.");
        graph.Reset(width * height, (int)edgePairs);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int v = graph.AddVertex(), p = v * 3;
                double fromSource, toSink;
                byte m = mask[v];
                if (m is ProbableBackground or ProbableForeground)
                {
                    fromSource = -Math.Log(background.Probability(image[p], image[p + 1], image[p + 2]));
                    toSink = -Math.Log(foreground.Probability(image[p], image[p + 1], image[p + 2]));
                }
                else if (m == Background)
                {
                    fromSource = 0;
                    toSink = Lambda;
                }
                else
                {
                    fromSource = Lambda;
                    toSink = 0;
                }
                graph.AddTermWeights(v, fromSource, toSink);
                if (x > 0)
                    graph.AddEdges(v, v - 1, left[v], left[v]);
                if (x > 0 && y > 0)
                    graph.AddEdges(v, v - width - 1, upLeft[v], upLeft[v]);
                if (y > 0)
                    graph.AddEdges(v, v - width, up[v], up[v]);
                if (x < width - 1 && y > 0)
                    graph.AddEdges(v, v - width + 1, upRight[v], upRight[v]);
            }
        }
        return true;
    }

    /// <summary>OpenCV's GrabCut GMM: weights, means and covariances in one 65-double model, with cached inverse covariances.</summary>
    private sealed class Gmm
    {
        public const int Components = 5;

        private readonly double[] _coefs = new double[Components];
        private readonly double[] _mean = new double[Components * 3];
        private readonly double[] _cov = new double[Components * 9];
        private readonly double[] _inverseCovs = new double[Components * 9];
        private readonly double[] _normalizers = new double[Components];
        private readonly double[] _sums = new double[Components * 3];
        private readonly double[] _prods = new double[Components * 9];
        private readonly int[] _sampleCounts = new int[Components];
        private int _totalSampleCount;

        public double Probability(double c0, double c1, double c2)
        {
            double res = 0;
            for (int ci = 0; ci < Components; ci++)
                res += _coefs[ci] * Component(ci, c0, c1, c2);
            return res;
        }

        public int WhichComponent(double c0, double c1, double c2)
        {
            int k = 0;
            double max = 0;
            for (int ci = 0; ci < Components; ci++)
            {
                double p = Component(ci, c0, c1, c2);
                if (p > max)
                {
                    k = ci;
                    max = p;
                }
            }
            return k;
        }

        public void InitLearning()
        {
            Array.Clear(_sums);
            Array.Clear(_prods);
            Array.Clear(_sampleCounts);
            _totalSampleCount = 0;
        }

        public void AddSample(int ci, double c0, double c1, double c2)
        {
            int s = ci * 3, q = ci * 9;
            _sums[s] += c0; _sums[s + 1] += c1; _sums[s + 2] += c2;
            _prods[q] += c0 * c0; _prods[q + 1] += c0 * c1; _prods[q + 2] += c0 * c2;
            _prods[q + 3] += c1 * c0; _prods[q + 4] += c1 * c1; _prods[q + 5] += c1 * c2;
            _prods[q + 6] += c2 * c0; _prods[q + 7] += c2 * c1; _prods[q + 8] += c2 * c2;
            _sampleCounts[ci]++;
            _totalSampleCount++;
        }

        /// <summary>False where OpenCV's determinant assertion fails.</summary>
        public bool EndLearning()
        {
            for (int ci = 0; ci < Components; ci++)
            {
                int n = _sampleCounts[ci];
                if (n == 0)
                {
                    _coefs[ci] = 0;
                    continue;
                }
                double invN = 1.0 / n;
                _coefs[ci] = (double)n / _totalSampleCount;
                int s = ci * 3, q = ci * 9;
                double m0 = _mean[s] = _sums[s] * invN, m1 = _mean[s + 1] = _sums[s + 1] * invN, m2 = _mean[s + 2] = _sums[s + 2] * invN;
                double[] c = _cov;
                c[q] = _prods[q] * invN - m0 * m0; c[q + 1] = _prods[q + 1] * invN - m0 * m1; c[q + 2] = _prods[q + 2] * invN - m0 * m2;
                c[q + 3] = _prods[q + 3] * invN - m1 * m0; c[q + 4] = _prods[q + 4] * invN - m1 * m1; c[q + 5] = _prods[q + 5] * invN - m1 * m2;
                c[q + 6] = _prods[q + 6] * invN - m2 * m0; c[q + 7] = _prods[q + 7] * invN - m2 * m1; c[q + 8] = _prods[q + 8] * invN - m2 * m2;
                if (!InverseAndDeterminant(ci, 0.01))
                    return false;
            }
            return true;
        }

        public void CopyModel(Span<double> model)
        {
            if (model.Length != ModelLength)
                throw new ArgumentException($"A GrabCut model holds {ModelLength} doubles.", nameof(model));
            _coefs.CopyTo(model);
            _mean.CopyTo(model[Components..]);
            _cov.CopyTo(model[(Components * 4)..]);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private double Component(int ci, double c0, double c1, double c2)
        {
            if (!(_coefs[ci] > 0))
                return 0;
            int s = ci * 3;
            double d0 = c0 - _mean[s], d1 = c1 - _mean[s + 1], d2 = c2 - _mean[s + 2];
            double[] ic = _inverseCovs;
            int q = ci * 9;
            double mult = d0 * (d0 * ic[q] + d1 * ic[q + 3] + d2 * ic[q + 6])
                + d1 * (d0 * ic[q + 1] + d1 * ic[q + 4] + d2 * ic[q + 7])
                + d2 * (d0 * ic[q + 2] + d1 * ic[q + 5] + d2 * ic[q + 8]);
            return _normalizers[ci] * Math.Exp(-0.5 * mult);
        }

        private bool InverseAndDeterminant(int ci, double singularFix)
        {
            double[] c = _cov;
            int q = ci * 9;
            double dtrm = Determinant(c, q);
            if (dtrm <= 1e-6 && singularFix > 0)
            {
                c[q] += singularFix;
                c[q + 4] += singularFix;
                c[q + 8] += singularFix;
                dtrm = Determinant(c, q);
            }
            if (!(dtrm > DoubleEpsilon))
                return false;
            // OpenCV recomputes 1.0f / sqrt(covDeterms[ci]) per pixel; the value is the same every time.
            _normalizers[ci] = 1.0 / Math.Sqrt(dtrm);
            double inv = 1.0 / dtrm;
            // inverseCovs[ci][row][col] stored row-major at q + row * 3 + col, as OpenCV indexes it.
            double[] ic = _inverseCovs;
            ic[q] = (c[q + 4] * c[q + 8] - c[q + 5] * c[q + 7]) * inv;
            ic[q + 3] = -(c[q + 3] * c[q + 8] - c[q + 5] * c[q + 6]) * inv;
            ic[q + 6] = (c[q + 3] * c[q + 7] - c[q + 4] * c[q + 6]) * inv;
            ic[q + 1] = -(c[q + 1] * c[q + 8] - c[q + 2] * c[q + 7]) * inv;
            ic[q + 4] = (c[q] * c[q + 8] - c[q + 2] * c[q + 6]) * inv;
            ic[q + 7] = -(c[q] * c[q + 7] - c[q + 1] * c[q + 6]) * inv;
            ic[q + 2] = (c[q + 1] * c[q + 5] - c[q + 2] * c[q + 4]) * inv;
            ic[q + 5] = -(c[q] * c[q + 5] - c[q + 2] * c[q + 3]) * inv;
            ic[q + 8] = (c[q] * c[q + 4] - c[q + 1] * c[q + 3]) * inv;
            return true;
        }

        private static double Determinant(double[] c, int q) =>
            c[q] * (c[q + 4] * c[q + 8] - c[q + 5] * c[q + 7]) - c[q + 1] * (c[q + 3] * c[q + 8] - c[q + 5] * c[q + 6])
            + c[q + 2] * (c[q + 3] * c[q + 7] - c[q + 4] * c[q + 6]);
    }
}
