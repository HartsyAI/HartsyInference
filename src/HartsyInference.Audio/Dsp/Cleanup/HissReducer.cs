using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>Turns hiss down in the quiet moments of music. It needs no model and no knowledge of where the audio comes from.</summary>
/// <remarks>The noise is estimated twice, between the partials of each frame and as the steady floor of each frequency over some seconds, and
/// only sounds near it are lowered, only above 1 kHz and only where the band is far under its loud parts. One gain serves all channels, so the
/// stereo image stays. It cannot tell soft treble from hiss: in quiet passages of clean music it makes the treble darker.</remarks>
internal static class HissReducer
{
    private const double FadeFromHz = 1000, FadeToHz = 2000, HighestHz = 21000, BandRatio = 1.26, PowerFloor = 1e-12;
    private const double ValleyHz = 280, ValleyPart = 1 / 12.0, ValleyQuantile = 0.25, ValleyScale = 1.6;
    private const double SteadySeconds = 5, SteadyQuantile = 0.1, SteadyScale = 1.5, SteadyFromDb = 12, SteadyFullDb = 20;
    private const int ValleyStep = 8, Decimation = 4, SteadyStep = 32, GainBins = 5, SteadyBins = 9, HoldFrames = 9, FramesPerBlock = 128;

    /// <summary>The audio with less hiss, in new arrays.</summary>
    public static float[][] Reduce(float[][] channels, int sampleRate, HissReduction settings, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(channels);
        ArgumentNullException.ThrowIfNull(settings);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        if (channels.Length == 0 || channels[0].Length == 0) return channels;
        return new Pass(channels, sampleRate, settings, cancel).Run();
    }

    /// <summary>One run over one piece of audio: levels of the whole first, then the gains and the output block by block.</summary>
    private sealed class Pass
    {
        private readonly float[][] _channels;
        private readonly HissReduction _settings;
        private readonly CancellationToken _cancel;
        private readonly int _size, _hop, _bins, _frames, _samples, _rate;
        private readonly float[] _window;
        private readonly (int From, int To)[] _bands;
        // For every bin: the band centre under it and how far it lies towards the next one.
        private readonly (int Band, double Part)[] _between;

        public Pass(float[][] channels, int sampleRate, HissReduction settings, CancellationToken cancel)
        {
            (_channels, _settings, _cancel, _samples, _rate) = (channels, settings, cancel, channels[0].Length, sampleRate);
            // The next power of two over 30 ms: 43 ms at 48 kHz, and never more than 60 ms.
            _size = Fft.NextPow2((int)(0.03 * sampleRate));
            (_hop, _bins) = (_size / 4, _size / 2 + 1);
            _frames = (_samples + 2 * _size) / _hop + 1;
            _window = [.. HannWindow.Get(_size).Select(MathF.Sqrt)];
            List<(int, int)> bands = [];
            List<double> centres = [];
            for (double from = FadeFromHz; from < HighestHz; from *= BandRatio)
            {
                int first = (int)(from * _size / sampleRate), end = Math.Min(_bins, (int)(from * BandRatio * _size / sampleRate));
                if (end <= first) break;
                bands.Add((first, end));
                centres.Add(Math.Log(from * Math.Sqrt(BandRatio)));
            }
            _bands = [.. bands];
            _between = new (int, double)[_bins];
            for (int bin = 0; bin < _bins && _bands.Length > 0; bin++)
            {
                double place = Math.Log(Math.Max(1, bin * (double)sampleRate / _size)), step = Math.Log(BandRatio);
                double at = Math.Clamp((place - centres[0]) / step, 0, _bands.Length - 1);
                int band = Math.Min((int)at, Math.Max(0, _bands.Length - 2));
                _between[bin] = (band, at - band);
            }
        }

        public float[][] Run()
        {
            if (_bands.Length == 0) return _channels;
            double[][] levels = [.. _bands.Select(_ => new double[_frames])];
            int kept = (_frames + Decimation - 1) / Decimation;
            float[] history = new float[kept * _bins];
            long work = (long)_frames * ((_channels.Length + 1) / 2) * FramePartition.TransformWork(_size);
            int blocks = FramePartition.BlockCount(_frames, FramesPerBlock);
            CpuParallel.For(blocks, work, block =>
            {
                _cancel.ThrowIfCancellationRequested();
                Block held = Load(block, 1);
                float[] wide = new float[_bins];
                for (int frame = held.First; frame < held.Last; frame++)
                {
                    ReadOnlySpan<float> power = held.InTime.AsSpan((frame - held.From) * _bins, _bins);
                    for (int band = 0; band < _bands.Length; band++)
                    {
                        double sum = 0;
                        foreach (float value in power[_bands[band].From.._bands[band].To]) sum += value;
                        levels[band][frame] = sum / (_bands[band].To - _bands[band].From);
                    }
                    if (frame % Decimation != 0) continue;
                    RunningWindow.Mean(held.Smooth.AsSpan((frame - held.From) * _bins, _bins), wide, SteadyBins);
                    wide.CopyTo(history, frame / Decimation * _bins);
                }
            });

            (double[][] quiet, double[] range) = Quiet(levels);
            float[] steady = Steady(history, kept, out int columns);
            float[][] output = [.. _channels.Select(_ => new float[_samples])];
            BlockPasses.Run(blocks, 2 * work, block =>
            {
                _cancel.ThrowIfCancellationRequested();
                Render(block, quiet, range, steady, columns, output);
            });
            return output;
        }

        /// <summary>How quiet each band is in each frame, 0 to 1, and how much each band's level moves over the whole, 0 to 1.</summary>
        private (double[][] Quiet, double[] Range) Quiet(double[][] levels)
        {
            double[][] quiet = [.. levels.Select(level => new double[level.Length])];
            double[] range = new double[levels.Length], mean = new double[_frames], held = new double[_frames];
            for (int band = 0; band < levels.Length; band++)
            {
                float[] sorted = [.. levels[band].Select(value => (float)value)];
                Array.Sort(sorted);
                double loud = Decibel(SampleQuantile.OfSorted(sorted, 0.95));
                double moves = loud - Decibel(SampleQuantile.OfSorted(sorted, 0.05) + PowerFloor);
                range[band] = Math.Clamp((moves - SteadyFromDb) / (SteadyFullDb - SteadyFromDb), 0, 1);
                // The loudest frame around counts, which protects attacks and the start of a decay.
                RunningWindow.Mean(levels[band], mean, 3);
                RunningWindow.Max(mean, held, HoldFrames);
                for (int frame = 0; frame < _frames; frame++)
                    quiet[band][frame] = Math.Clamp((loud - Decibel(held[frame]) - _settings.QuietFromDb)
                        / (_settings.QuietFullDb - _settings.QuietFromDb), 0, 1);
            }
            return (quiet, range);
        }

        /// <summary>The logarithm of the steady floor of each bin, at every <see cref="SteadyStep"/>th kept frame.</summary>
        private float[] Steady(float[] history, int kept, out int columns)
        {
            int count = columns = (kept + SteadyStep - 2) / SteadyStep + 1, reach = (int)(SteadySeconds * _rate / _hop) / Decimation;
            float[] floor = new float[columns * _bins];
            CpuParallel.For(columns, (long)columns * _bins * 2 * reach * 8, column =>
            {
                _cancel.ThrowIfCancellationRequested();
                int centre = Math.Min(column * SteadyStep, kept - 1), from = Math.Max(0, centre - reach), to = Math.Min(kept, centre + reach + 1);
                float[] values = new float[to - from];
                for (int bin = 0; bin < _bins; bin++)
                {
                    for (int i = from; i < to; i++) values[i - from] = history[i * _bins + bin];
                    Array.Sort(values);
                    floor[column * _bins + bin] = (float)Math.Log(values[(int)(SteadyQuantile * (values.Length - 1))] * SteadyScale);
                }
            });
            return floor;
        }

        private void Render(int block, double[][] quiet, double[] range, float[] steady, int columns, float[][] output)
        {
            int smoothing = _settings.SmoothFrames / 2;
            Block held = Load(block, smoothing + 1);
            int rows = held.To - held.From;
            float[] share = new float[rows * _bins], line = new float[_bins], valley = new float[_bins], gain = new float[_bins];
            for (int frame = Math.Max(held.From, held.First - smoothing); frame < Math.Min(held.To, held.Last + smoothing); frame++)
            {
                ReadOnlySpan<float> power = held.Smooth.AsSpan((frame - held.From) * _bins, _bins);
                Valley(power, valley);
                double place = frame / (double)(Decimation * SteadyStep);
                int column = Math.Min((int)place, Math.Max(0, columns - 2)), next = Math.Min(column + 1, columns - 1);
                double part = place - column;
                for (int bin = 0; bin < _bins; bin++)
                {
                    double fade = Math.Clamp((bin * (double)_rate / _size - FadeFromHz) / (FadeToHz - FadeFromHz), 0, 1);
                    (int band, double to) = _between[bin];
                    int above = Math.Min(band + 1, _bands.Length - 1);
                    double calm = quiet[band][frame] + (quiet[above][frame] - quiet[band][frame]) * to;
                    line[bin] = 0;
                    if (fade == 0 || calm == 0) continue;
                    double moves = range[band] + (range[above] - range[band]) * to;
                    double level = Math.Log(power[bin]), floor = steady[column * _bins + bin] * (1 - part) + steady[next * _bins + bin] * part;
                    line[bin] = (float)(fade * Math.Max(Near(level - valley[bin]) * calm, Near(level - floor) * moves * Math.Min(1, 2 * calm)));
                }
                RunningWindow.Mean(line, share.AsSpan((frame - held.From) * _bins, _bins), GainBins);
            }

            FrameTransform transform = new(_size);
            float[] re = new float[_size], im = new float[_size];
            for (int frame = held.First; frame < held.Last; frame++)
            {
                for (int bin = 0; bin < _bins; bin++)
                {
                    double sum = 0;
                    for (int other = frame - smoothing; other <= frame + smoothing; other++)
                        sum += share[(RunningWindow.Mirror(other, _frames) - held.From) * _bins + bin];
                    gain[bin] = (float)Math.Pow(10, -_settings.DepthDb / 20 * sum / _settings.SmoothFrames);
                }
                for (int channel = 0; channel < _channels.Length; channel += 2)
                {
                    Analyse(transform, channel, frame, re, im);
                    for (int bin = 0; bin < _size; bin++)
                    {
                        float factor = gain[bin < _bins ? bin : _size - bin];
                        re[bin] *= factor;
                        im[bin] *= factor;
                    }
                    transform.Inverse(re, im);
                    Add(re, output[channel], frame);
                    if (channel + 1 < _channels.Length) Add(im, output[channel + 1], frame);
                }
            }
        }

        /// <summary>1 for a sound at the noise floor, 0 for one well above it; <paramref name="distance"/> is a natural logarithm of power.</summary>
        private double Near(double distance)
        {
            double above = 10 / Math.Log(10) * distance;
            double near = Math.Clamp((_settings.KeepAboveDb - above) / (_settings.KeepAboveDb - HissReduction.FullBelowDb), 0, 1);
            return near * near * (3 - 2 * near);
        }

        /// <summary>The logarithm of the level between the partials around each bin.</summary>
        private void Valley(ReadOnlySpan<float> power, float[] floor)
        {
            int steps = (_bins - 1) / ValleyStep + 1, narrow = (int)Math.Round(ValleyHz * _size / _rate);
            Span<float> places = stackalloc float[steps];
            float[] values = new float[_bins];
            for (int step = 0; step < steps; step++)
            {
                int bin = step * ValleyStep, half = Math.Max(narrow, (int)(bin * ValleyPart)), from = Math.Max(0, bin - half);
                int to = Math.Min(_bins, bin + half + 1), rank = (int)(ValleyQuantile * Math.Min(2 * half, _bins - 1 - from));
                Span<float> around = values.AsSpan(0, to - from);
                power[from..to].CopyTo(around);
                around.Sort();
                places[step] = (float)Math.Log(around[rank] * ValleyScale);
            }
            for (int bin = 0; bin < _bins; bin++)
            {
                int step = Math.Min(bin / ValleyStep, steps - 2);
                float part = (bin - step * ValleyStep) / (float)ValleyStep;
                floor[bin] = places[step] + (places[step + 1] - places[step]) * part;
            }
        }

        /// <summary>The power of a block of frames and <paramref name="margin"/> more on each side, averaged over three frames, then also over three
        /// bins. The outermost frame on a side is whole only at an end of the audio.</summary>
        private Block Load(int block, int margin)
        {
            int first = block * FramesPerBlock, last = Math.Min(_frames, first + FramesPerBlock);
            int from = Math.Max(0, first - margin), to = Math.Min(_frames, last + margin), rows = to - from;
            float[] power = new float[rows * _bins], inTime = new float[rows * _bins], smooth = new float[rows * _bins];
            FrameTransform transform = new(_size);
            float[] re = new float[_size], im = new float[_size];
            for (int row = 0; row < rows; row++)
            {
                Span<float> line = power.AsSpan(row * _bins, _bins);
                line.Fill((float)PowerFloor);
                for (int channel = 0; channel < _channels.Length; channel += 2)
                {
                    Analyse(transform, channel, from + row, re, im);
                    for (int bin = 0; bin < _bins; bin++)
                    {
                        int mirror = bin == 0 ? 0 : _size - bin;
                        // The two channels' powers add up to the mean of the pair's powers at a bin and its mirror.
                        line[bin] += (re[bin] * re[bin] + im[bin] * im[bin] + re[mirror] * re[mirror] + im[mirror] * im[mirror]) / 2;
                    }
                }
            }
            for (int row = 0; row < rows; row++)
            {
                int before = RunningWindow.Mirror(row - 1, rows) * _bins, after = RunningWindow.Mirror(row + 1, rows) * _bins, at = row * _bins;
                for (int bin = 0; bin < _bins; bin++) inTime[at + bin] = (power[before + bin] + power[at + bin] + power[after + bin]) / 3;
                RunningWindow.Mean(inTime.AsSpan(at, _bins), smooth.AsSpan(at, _bins), 3);
            }
            return new Block(from, to, first, last, inTime, smooth);
        }

        /// <summary>The spectrum of a frame of one channel and, as the imaginary part of the signal, the next one.</summary>
        private void Analyse(FrameTransform transform, int channel, int frame, float[] re, float[] im)
        {
            Cut(_channels[channel], re);
            if (channel + 1 < _channels.Length) Cut(_channels[channel + 1], im);
            else Array.Clear(im);
            transform.Forward(re, im);

            void Cut(float[] signal, float[] target)
            {
                Array.Clear(target);
                long start = (long)frame * _hop - _size;
                for (int i = (int)Math.Max(0, -start); i < Math.Min(_size, _samples - start); i++) target[i] = signal[start + i] * _window[i];
            }
        }

        private void Add(float[] part, float[] signal, int frame)
        {
            // Four squared windows overlap and add up to 2.
            long start = (long)frame * _hop - _size;
            for (int i = (int)Math.Max(0, -start); i < Math.Min(_size, _samples - start); i++) signal[start + i] += part[i] * _window[i] / 2;
        }

        private static double Decibel(double power) => 10 * Math.Log10(power);

        /// <summary>Frames <paramref name="From"/> to <paramref name="To"/>, of which <paramref name="First"/> to <paramref name="Last"/> are the
        /// block's own.</summary>
        private sealed record Block(int From, int To, int First, int Last, float[] InTime, float[] Smooth);
    }
}
