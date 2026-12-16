using HartsyInference.Audio.Dsp.Filtering;
using HartsyInference.Audio.Preprocessing;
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

    [Theory]
    [InlineData("r160", 160.0)]
    [InlineData("r1000", 1000.0)]
    public void WholeChain_MatchesMneAtOtherRecordingRates(string prefix, double rate)
    {
        // 160 Hz upsamples to 200 Hz (bins are added; 75 Hz plus its transition ends exactly at Nyquist); 1000 Hz downsamples and lists 300 Hz twice (both mains bases).
        using SafeTensorsLoader want = new();
        want.Load(Reference);
        double[][] input = Rows(Read(want, prefix + "_in"), 1);
        RecordingFilterConfig config = new() { TargetRate = Target, NotchBase = [50.0, 60.0], HighPassHz = 0.1, LowPassHz = 75.0 };
        double[] frequencies = Read(want, prefix + "_notch_freqs");
        Assert.Equal(frequencies, RecordingFilter.NotchFrequencies(config.NotchBase, rate / 2).ToArray());
        double[] notched = ZeroPhaseFirFilter.Apply(input[0], FirDesign.NotchBands(rate, frequencies.ToList()));
        double dNotch = MaxAbsDiff(notched, Read(want, prefix + "_notch"));
        double[][] processed = RecordingFilter.Process(input, rate, config);
        double dFinal = MaxAbsDiff(processed, Read(want, prefix + "_final"));
        output.WriteLine($"{rate} Hz -> {Target} Hz: notch max|diff| {dNotch:E2}, whole chain {dFinal:E2}");
        Assert.True(dNotch < 1e-18, $"notch {dNotch:E2}");
        Assert.True(dFinal < 1e-13, $"chain {dFinal:E2}");
    }

    [Fact]
    public void Process_RefusesNonFiniteSamplesAndRatesThatAreNotPositive()
    {
        RecordingFilterConfig config = new() { TargetRate = Target, HighPassHz = 0.1 };
        double[][] good = [new double[4000], new double[4000]];
        double[][] bad = [new double[4000], new double[4000]];
        bad[1][1234] = double.NaN;
        ArgumentException nan = Assert.Throws<ArgumentException>(() => RecordingFilter.Process(bad, Rate, config));
        Assert.Contains("Channel 1", nan.Message);
        Assert.Contains("1234", nan.Message);
        bad[1][1234] = double.PositiveInfinity;
        Assert.Throws<ArgumentException>(() => RecordingFilter.Process(bad, Rate, config));
        foreach (double rate in new[] { 0.0, -256.0, double.NaN, double.PositiveInfinity })
        {
            Assert.Throws<ArgumentException>(() => RecordingFilter.Process(good, rate, config));
            Assert.Throws<ArgumentException>(() => RecordingFilter.Process(good, Rate, config with { TargetRate = rate }));
        }
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-50.0)]
    [InlineData(0.5)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void NotchFrequencies_RefuseABaseThatIsNotFiniteOrBelowOneHertz(double bad)
    {
        Assert.Throws<ArgumentException>(() => RecordingFilter.NotchFrequencies([50.0, bad], 100.0));
        Assert.Equal([50.0, 100.0], RecordingFilter.NotchFrequencies([50.0], 128.0));
    }

    [Fact]
    public void Process_RefusesWhatIsTooBigBeforeAnyWork_AndStopsWhenCancelled()
    {
        RecordingFilterConfig config = new() { TargetRate = Target, HighPassHz = 0.1, LowPassHz = 75 };
        // a rate of 1e7 Hz would design a kernel of tens of millions of taps; the signal is never touched (a null array would throw first if it were)
        ArgumentException fast = Assert.Throws<ArgumentException>(() => RecordingFilter.PlanOutputSamples(2, 4000, 1e7, config));
        Assert.Contains("at most", fast.Message);
        Assert.Throws<ArgumentException>(() => RecordingFilter.PlanOutputSamples(2, 4000, Rate, config with { TargetRate = 1e7 }));
        // 4096 channels of 2^20 samples are 2^32 values
        ArgumentException many = Assert.Throws<ArgumentException>(() => RecordingFilter.PlanOutputSamples(4096, 1 << 20, 1000, config));
        Assert.Contains("limit", many.Message);
        // the output counts too: 1 channel of 2^26 samples at 1 kHz resampled to 100 kHz
        Assert.Throws<ArgumentException>(() => RecordingFilter.PlanOutputSamples(16, 1 << 26, 1000, config with { TargetRate = 100_000 }));
        Assert.Equal(FourierResampler.OutputLength(36 * 256, Rate, Target), RecordingFilter.PlanOutputSamples(3, 36 * 256, Rate, config));
        Assert.Equal(1000, RecordingFilter.PlanOutputSamples(3, 1000, Target, config));

        using CancellationTokenSource cancelled = new();
        cancelled.Cancel();
        double[][] channels = [new double[40000], new double[40000]];
        Assert.ThrowsAny<OperationCanceledException>(() => RecordingFilter.Process(channels, Rate, config, cancelled.Token));
    }

    [Fact]
    public void Process_GivesTheSameChannelsWhetherTheyRunTogetherOrAlone()
    {
        Random rng = new(5);
        double[][] channels = new double[5][];
        for (int c = 0; c < channels.Length; c++)
        {
            channels[c] = Enumerable.Range(0, 3000).Select(_ => rng.NextDouble() - 0.5).ToArray();
        }
        RecordingFilterConfig config = new() { TargetRate = Target, NotchBase = [50.0], HighPassHz = 1.0, LowPassHz = 70.0, RobustScale = false };
        double[][] together = RecordingFilter.Process(channels, Rate, config);
        for (int c = 0; c < channels.Length; c++)
        {
            Assert.Equal(together[c], RecordingFilter.Process([channels[c]], Rate, config)[0]);
        }
    }

    /// <summary>One measurement for the pull request, not a regression test: 64 channels of 10 minutes at 1000 Hz through the whole chain, with time and peak memory.</summary>
    [Fact]
    public void Process_SpeedOnALongRecording()
    {
        if (Environment.GetEnvironmentVariable("HARTSY_FILTER_BENCH") != "1")
        {
            return;
        }
        Random rng = new(9);
        double[][] channels = new double[64][];
        for (int c = 0; c < channels.Length; c++)
        {
            channels[c] = Enumerable.Range(0, 600_000).Select(_ => rng.NextDouble() - 0.5).ToArray();
        }
        RecordingFilterConfig config = new() { TargetRate = Target, NotchBase = [50.0, 60.0], HighPassHz = 0.1, LowPassHz = 75.0 };
        long before = GC.GetTotalAllocatedBytes(true);
        System.Diagnostics.Stopwatch watch = System.Diagnostics.Stopwatch.StartNew();
        double[][] processed = RecordingFilter.Process(channels, 1000.0, config);
        watch.Stop();
        using System.Diagnostics.Process self = System.Diagnostics.Process.GetCurrentProcess();
        output.WriteLine($"64 x 600000 samples at 1000 Hz: {watch.Elapsed.TotalSeconds:0.0} s, allocated {(GC.GetTotalAllocatedBytes(true) - before) / 1e9:0.0} GB, peak working set {self.PeakWorkingSet64 / 1e9:0.0} GB, {Environment.ProcessorCount} logical cores");
        Assert.Equal(120_000, processed[0].Length);
    }
}
