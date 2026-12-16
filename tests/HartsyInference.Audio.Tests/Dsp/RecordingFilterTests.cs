using HartsyInference.Audio.Dsp.Filtering;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Dsp;

/// <summary>The recording filters against MNE 1.13.2's own filter code and scikit-learn's RobustScaler
/// (<c>tools/parity/universal_brain_preprocess_reference.py</c>, CPU float64, 3 EEG channels of 36 s at 256 Hz): kernels, then each stage.</summary>
public sealed unsafe class RecordingFilterTests(ITestOutputHelper output)
{
    private const double Rate = 256.0;
    private const double Target = 200.0;

    private static readonly string Reference = Path.Combine(AppContext.BaseDirectory, "Fixtures", "UniversalBrain", "recording_filter_reference.safetensors");

    private static double[] Read(SafeTensorsLoader loader, string name)
    {
        Tensor t = loader.GetTensor(name);
        return new ReadOnlySpan<double>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private static double[][] Rows(double[] flat, int rows)
    {
        int length = flat.Length / rows;
        double[][] result = new double[rows][];
        for (int r = 0; r < rows; r++)
        {
            result[r] = flat.AsSpan(r * length, length).ToArray();
        }
        return result;
    }

    private static double MaxAbsDiff(double[] a, double[] b)
    {
        Assert.Equal(b.Length, a.Length);
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        }
        return worst;
    }

    private static double MaxAbsDiff(double[][] a, double[] b) => MaxAbsDiff(a.SelectMany(r => r).ToArray(), b);

    [Fact]
    public void DoubleFft_MatchesDirectDft_ForPowerOfTwoAndOtherLengths()
    {
        foreach (int n in new[] { 1, 2, 8, 13, 100, 257 })
        {
            double[] re = new double[n];
            double[] im = new double[n];
            Random rng = new(n);
            for (int i = 0; i < n; i++)
            {
                re[i] = rng.NextDouble() - 0.5;
                im[i] = rng.NextDouble() - 0.5;
            }
            double[] wantRe = new double[n];
            double[] wantIm = new double[n];
            for (int k = 0; k < n; k++)
            {
                for (int j = 0; j < n; j++)
                {
                    double angle = -2.0 * Math.PI * ((long)k * j % n) / n;
                    wantRe[k] += re[j] * Math.Cos(angle) - im[j] * Math.Sin(angle);
                    wantIm[k] += re[j] * Math.Sin(angle) + im[j] * Math.Cos(angle);
                }
            }
            double[] origRe = (double[])re.Clone();
            double[] origIm = (double[])im.Clone();
            DoubleFft.Forward(re, im);
            Assert.True(MaxAbsDiff(re, wantRe) < 1e-12 && MaxAbsDiff(im, wantIm) < 1e-12, $"forward length {n}");
            DoubleFft.Inverse(re, im);
            Assert.True(MaxAbsDiff(re, origRe) < 1e-12 && MaxAbsDiff(im, origIm) < 1e-12, $"round trip length {n}");
        }
    }

    [Fact]
    public void ReflectLimited_ReflectsOddlyAndZeroFillsPastTheSignal()
    {
        double[] x = [1.0, 2.0, 4.0];
        Assert.Equal([0.0, 2.0 * 1 - 4.0, 2.0 * 1 - 2.0, 1.0, 2.0, 4.0, 2.0 * 4 - 2.0, 2.0 * 4 - 1.0, 0.0],
            EdgePadding.ReflectLimited(x, 3, 3));
    }

    [Fact]
    public void NotchFrequencies_AreHarmonicsBelowNyquistAndKeepTheirStopBandBelowIt()
    {
        Assert.Equal([50.0, 100.0, 60.0, 120.0], RecordingFilter.NotchFrequencies([50.0, 60.0], Rate / 2));
        List<double> wide = RecordingFilter.NotchFrequencies([50.0], 500.0);
        Assert.Equal([50.0, 100.0, 150.0, 200.0, 250.0, 300.0], wide);
    }

    [Fact]
    public void RobustScaling_UsesMedianAndInterquartileRangeAndLeavesFlatChannelsAlone()
    {
        (double center, double scale) = RobustScaling.Fit([1.0, 2.0, 3.0, 4.0, 10.0]);
        Assert.Equal(3.0, center);
        Assert.Equal(2.0, scale);
        Assert.Equal(1.0, RobustScaling.Fit([5.0, 5.0, 5.0]).Scale);
    }

    [Fact]
    public void KernelsAndStages_MatchMne()
    {
        if (!File.Exists(Reference))
        {
            Assert.Fail($"Missing fixture {Reference}");
        }
        using SafeTensorsLoader want = new();
        want.Load(Reference);

        double[] notchFreqs = Read(want, "notch_freqs");
        List<double> notches = RecordingFilter.NotchFrequencies([50.0, 60.0], Rate / 2);
        Assert.Equal(notchFreqs, notches.ToArray());

        double[] notchKernel = FirDesign.NotchBands(Rate, notches);
        double[] bandKernel = FirDesign.BandPass(Rate, 0.1, 75.0);
        double kNotch = MaxAbsDiff(notchKernel, Read(want, "kernel_notch"));
        double kBand = MaxAbsDiff(bandKernel, Read(want, "kernel_band"));
        double kHigh = MaxAbsDiff(FirDesign.HighPass(Rate, 0.1), Read(want, "kernel_high"));
        double kLow = MaxAbsDiff(FirDesign.LowPass(Rate, 75.0), Read(want, "kernel_low"));
        output.WriteLine($"kernel max|diff| notch {kNotch:E2} band {kBand:E2} high {kHigh:E2} low {kLow:E2}");
        Assert.True(kNotch < 1e-14 && kBand < 1e-14 && kHigh < 1e-14 && kLow < 1e-14);

        double[][] input = Rows(Read(want, "x_in"), 3);
        double[][] notched = new double[3][];
        double[][] banded = new double[3][];
        for (int c = 0; c < 3; c++)
        {
            notched[c] = ZeroPhaseFirFilter.Apply(input[c], notchKernel);
            banded[c] = ZeroPhaseFirFilter.Apply(notched[c], bandKernel);
        }
        double dNotch = MaxAbsDiff(notched, Read(want, "x_notch"));
        double dBand = MaxAbsDiff(banded, Read(want, "x_band"));
        output.WriteLine($"stage max|diff| notch {dNotch:E2} band-pass {dBand:E2}");
        Assert.True(dNotch < 1e-18, $"notch {dNotch:E2}");
        Assert.True(dBand < 1e-18, $"band-pass {dBand:E2}");

        double[][] resampled = new double[3][];
        for (int c = 0; c < 3; c++)
        {
            resampled[c] = FourierResampler.Resample(banded[c], Rate, Target);
        }
        double dRes = MaxAbsDiff(resampled, Read(want, "x_res"));
        output.WriteLine($"resample 256 -> 200 Hz max|diff| {dRes:E2}");
        Assert.True(dRes < 1e-18, $"resample {dRes:E2}");

        (double Center, double Scale)[] fitted = RobustScaling.FitAndApply(resampled);
        Assert.True(MaxAbsDiff([fitted[0].Center, fitted[1].Center, fitted[2].Center], Read(want, "scaler_center")) < 1e-15);
        double dScale = MaxAbsDiff(resampled, Read(want, "x_scaled"));
        output.WriteLine($"robust scaling max|diff| {dScale:E2}");
        Assert.True(dScale < 1e-13, $"scaled {dScale:E2}");
    }

    [Fact]
    public void RecordingFilter_RunsTheWholeChainAndRefusesARecordingShorterThanTheHighPassKernel()
    {
        using SafeTensorsLoader want = new();
        want.Load(Reference);
        double[][] input = Rows(Read(want, "x_in"), 3);
        RecordingFilterConfig config = new() { TargetRate = Target, NotchBase = [50.0, 60.0], HighPassHz = 0.1, LowPassHz = 75.0, Clamp = 20.0 };
        double[][] processed = RecordingFilter.Process(input, Rate, config);
        Assert.True(MaxAbsDiff(processed, Read(want, "x_scaled")) < 1e-13);
        float[][] window = RecordingFilter.Window(processed, 0, 1600, config.Clamp);
        Assert.Equal(1600, window[0].Length);

        double[][] shortRecording = [input[0].AsSpan(0, 2000).ToArray()];
        Assert.Throws<ArgumentException>(() => RecordingFilter.Process(shortRecording, Rate, config));
        double[][] dropped = RecordingFilter.Process(shortRecording, Rate, config with { RejectKernelLongerThanRecording = false });
        Assert.Equal(FourierResampler.OutputLength(2000, Rate, Target), dropped[0].Length);
    }
}
