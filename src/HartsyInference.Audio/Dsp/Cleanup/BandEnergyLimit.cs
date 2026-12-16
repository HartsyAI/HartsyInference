using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>Subtracts an estimated noise from audio without making a moment louder: in short blocks and wide bands, the estimate is scaled down
/// wherever subtracting it would add energy. An estimate made in long frames otherwise spreads from an attack into the silence before it.</summary>
/// <remarks>The bands come from linear-phase filters that add up to the whole, applied piece by piece, so only the output grows with the length
/// of the audio.</remarks>
internal static class BandEnergyLimit
{
    private const int TransformSize = 1 << 16, Margin = 6, MeanBlocks = 5;
    private const double BlockSeconds = 0.005, HalfTapSeconds = 0.0427;

    /// <summary>Where the bands start; the last one is open. What the noise holds under the first is left in the audio.</summary>
    private static readonly double[] EdgesHz = [400, 2000, 4000, 8000, 12000, 16000];

    /// <summary>The audio without the noise, in new arrays.</summary>
    /// <param name="allowedRise">Part of a block's energy that subtracting may add before the estimate is scaled.</param>
    public static float[][] Subtract(float[][] audio, float[][] noise, int sampleRate, double allowedRise, CancellationToken cancel)
    {
        int samples = audio[0].Length, block = Math.Max(1, (int)(BlockSeconds * sampleRate)), halfTaps = (int)(HalfTapSeconds * sampleRate);
        int blocks = (samples + block - 1) / block, core = (TransformSize - 2 * halfTaps) / block - 2 * Margin;
        if (core < 1) throw new NotSupportedException($"Audio at {sampleRate} Hz is not supported.");
        float[][] responses = Responses(sampleRate, halfTaps);
        float[][] output = [.. audio.Select(channel => (float[])channel.Clone())];
        int pieces = (blocks + core - 1) / core;
        long work = (long)pieces * audio.Length * (responses.Length + 1) * FramePartition.TransformWork(TransformSize);
        CpuParallel.For(pieces, work, piece =>
        {
            cancel.ThrowIfCancellationRequested();
            Piece(piece * core);
        });
        return output;

        void Piece(int firstBlock)
        {
            int lastBlock = Math.Min(blocks, firstBlock + core), held = lastBlock - firstBlock + 2 * Margin;
            // Place 0 of the transform is this sample; the first place the filters reach in full comes halfTaps later.
            long origin = (long)(firstBlock - Margin) * block - halfTaps;
            int from = (int)Math.Max(0, -origin), to = (int)Math.Min(held * block + 2 * halfTaps, samples - origin);
            FrameTransform transform = new(TransformSize);
            // Audio and noise are the two parts of one complex signal, which a symmetric filter keeps apart.
            float[][] re = Buffers(), im = Buffers(), bandAudio = Buffers(), bandNoise = Buffers();
            for (int channel = 0; channel < audio.Length; channel++)
            {
                audio[channel].AsSpan((int)(origin + from), to - from).CopyTo(re[channel].AsSpan(from));
                noise[channel].AsSpan((int)(origin + from), to - from).CopyTo(im[channel].AsSpan(from));
                transform.Forward(re[channel], im[channel]);
            }
            double[] energy = new double[held], size = new double[held], match = new double[held];
            foreach (float[] response in responses)
            {
                Array.Clear(energy);
                Array.Clear(size);
                Array.Clear(match);
                for (int channel = 0; channel < audio.Length; channel++)
                {
                    for (int k = 0; k < TransformSize; k++)
                    {
                        bandAudio[channel][k] = re[channel][k] * response[k];
                        bandNoise[channel][k] = im[channel][k] * response[k];
                    }
                    transform.Inverse(bandAudio[channel], bandNoise[channel]);
                    // Past the ends of the audio there is nothing to measure, only the filters running out.
                    for (int b = Math.Max(0, Margin - firstBlock); b < Math.Min(held, blocks - firstBlock + Margin); b++)
                    {
                        int start = halfTaps + b * block, stop = (int)Math.Min(start + block, samples - origin);
                        for (int i = start; i < stop; i++)
                        {
                            double x = bandAudio[channel][i], n = bandNoise[channel][i];
                            energy[b] += x * x;
                            size[b] += n * n;
                            match[b] += x * n;
                        }
                    }
                }
                double[] scale = Scales(energy, size, match, allowedRise);
                for (long at = (long)firstBlock * block; at < Math.Min((long)lastBlock * block, samples); at++)
                {
                    // A scale belongs to the middle of its block and runs straight to the next one.
                    double place = Math.Clamp(at / (double)block - 0.5, 0, blocks - 1);
                    int left = (int)place, index = left - firstBlock + Margin;
                    double factor = scale[index] + (scale[index + 1] - scale[index]) * (place - left);
                    for (int channel = 0; channel < audio.Length; channel++)
                        output[channel][at] -= (float)(factor * bandNoise[channel][(int)(at - origin)]);
                }
            }
        }

        float[][] Buffers() => [.. audio.Select(_ => new float[TransformSize])];
    }

    /// <summary>How much of the noise each block can lose without getting louder, judged over a few blocks around it.</summary>
    private static double[] Scales(double[] energy, double[] size, double[] match, double allowedRise)
    {
        double[] scale = new double[energy.Length], lowest = new double[energy.Length];
        for (int b = 0; b < scale.Length; b++)
        {
            double e = 0, d = 0, p = 0;
            for (int k = Math.Max(0, b - MeanBlocks / 2); k <= Math.Min(scale.Length - 1, b + MeanBlocks / 2); k++)
                (e, d, p) = (e + energy[k], d + size[k], p + match[k]);
            scale[b] = d - 2 * p > allowedRise * e ? Math.Clamp(p / (d + 1e-30), 0, 1) : 1;
        }
        RunningWindow.Min(scale, lowest, MeanBlocks);
        return lowest;
    }

    /// <summary>The frequency responses of the bands, real because the filters are symmetric around place 0.</summary>
    private static float[][] Responses(int sampleRate, int halfTaps)
    {
        float[][] low = [.. EdgesHz.Where(edge => edge < sampleRate / 2.0).Select(edge => LowPass(edge / sampleRate, halfTaps))];
        float[][] bands = new float[low.Length][];
        for (int band = 0; band < bands.Length; band++)
        {
            bands[band] = new float[TransformSize];
            for (int k = 0; k < TransformSize; k++) bands[band][k] = (band + 1 < bands.Length ? low[band + 1][k] : 1) - low[band][k];
        }
        return bands;
    }

    private static float[] LowPass(double cutoff, int halfTaps)
    {
        double[] taps = new double[halfTaps + 1];
        double sum = 0;
        for (int n = 0; n <= halfTaps; n++)
        {
            double sinc = n == 0 ? 2 * cutoff : Math.Sin(2 * Math.PI * cutoff * n) / (Math.PI * n);
            taps[n] = sinc * (0.5 + 0.5 * Math.Cos(Math.PI * n / (halfTaps + 1)));
            sum += n == 0 ? taps[n] : 2 * taps[n];
        }
        float[] re = new float[TransformSize], im = new float[TransformSize];
        for (int n = 0; n <= halfTaps; n++) re[n] = re[(TransformSize - n) % TransformSize] = (float)(taps[n] / sum);
        Fft.Transform(re, im, TransformSize);
        return re;
    }
}
