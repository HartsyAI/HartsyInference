using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Cleanup;

/// <summary>Short spectra that hold only what fits a repeat period: a Hann window of two periods, its halves added, and a transform of one
/// period. A signal that repeats with the period passes unchanged; all else is reduced to what falls on the period's harmonics.</summary>
/// <remarks>Frame k is centred half a period after sample k × period, and its phase counts from sample 0, so a steady pattern has the same
/// spectrum in every frame.</remarks>
internal static class PeriodFolding
{
    private const int FramesPerBlock = 32;

    /// <summary>Frames that cover <paramref name="samples"/> samples.</summary>
    public static int FrameCount(int samples, int period) => (samples + period) / period + 1;

    /// <summary>Non-negative frequencies in one spectrum.</summary>
    public static int BinCount(int period) => period / 2 + 1;

    /// <summary>Hands out the spectrum of every frame, from several threads: the frame, then the real and the imaginary parts, channel after
    /// channel.</summary>
    public static void Analyse(float[][] channels, int period, Action<int, float[], float[]> take, CancellationToken cancel)
    {
        int samples = channels[0].Length, frames = FrameCount(samples, period), bins = BinCount(period), half = period / 2;
        float[] window = HannWindow.Get(2 * period);
        CpuParallel.For(FramePartition.BlockCount(frames, FramesPerBlock), Work(frames, channels.Length, period), block =>
        {
            cancel.ThrowIfCancellationRequested();
            FrameTransform transform = new(period);
            float[] re = new float[period], im = new float[period];
            float[] outRe = new float[channels.Length * bins], outIm = new float[channels.Length * bins];
            for (int frame = block * FramesPerBlock; frame < Math.Min(frames, (block + 1) * FramesPerBlock); frame++)
            {
                for (int channel = 0; channel < channels.Length; channel += 2)
                {
                    bool pair = channel + 1 < channels.Length;
                    Fold(channels[channel], re, frame);
                    if (pair) Fold(channels[channel + 1], im, frame);
                    else Array.Clear(im);
                    transform.Forward(re, im);
                    for (int bin = 0; bin < bins; bin++)
                    {
                        int mirror = bin == 0 ? 0 : period - bin, at = channel * bins + bin;
                        outRe[at] = (re[bin] + re[mirror]) / 2;
                        outIm[at] = (im[bin] - im[mirror]) / 2;
                        if (!pair) continue;
                        outRe[at + bins] = (im[bin] + im[mirror]) / 2;
                        outIm[at + bins] = (re[mirror] - re[bin]) / 2;
                    }
                }
                take(frame, outRe, outIm);
            }
        });

        void Fold(float[] signal, float[] folded, int frame)
        {
            long start = (long)frame * period - half;
            for (int i = 0; i < period; i++)
            {
                long at = start + i;
                float value = at >= 0 && at < samples ? signal[at] * window[i] : 0;
                if (at + period < samples && at + period >= 0) value += signal[at + period] * window[i + period];
                folded[i < half ? i + period - half : i - half] = value;
            }
        }
    }

    /// <summary>The signal of <paramref name="samples"/> samples behind the spectra that <paramref name="give"/> writes, which gets cleared
    /// buffers laid out as in <see cref="Analyse"/> and is called from several threads.</summary>
    public static float[][] Synthesise(int channels, int samples, int period, Action<int, float[], float[]> give, CancellationToken cancel)
    {
        int frames = FrameCount(samples, period), bins = BinCount(period), half = period / 2;
        float[] window = HannWindow.Get(2 * period);
        float[][] output = new float[channels][];
        for (int channel = 0; channel < channels; channel++) output[channel] = new float[samples];
        BlockPasses.Run(FramePartition.BlockCount(frames, FramesPerBlock), Work(frames, channels, period), block =>
        {
            cancel.ThrowIfCancellationRequested();
            FrameTransform transform = new(period);
            float[] re = new float[period], im = new float[period];
            float[] inRe = new float[channels * bins], inIm = new float[channels * bins];
            for (int frame = block * FramesPerBlock; frame < Math.Min(frames, (block + 1) * FramesPerBlock); frame++)
            {
                Array.Clear(inRe);
                Array.Clear(inIm);
                give(frame, inRe, inIm);
                for (int channel = 0; channel < channels; channel += 2)
                {
                    bool pair = channel + 1 < channels;
                    for (int bin = 0; bin < bins; bin++)
                    {
                        int at = channel * bins + bin, mirror = bin == 0 ? 0 : period - bin;
                        (float a, float b) = (inRe[at], inIm[at]);
                        (float c, float d) = pair ? (inRe[at + bins], inIm[at + bins]) : (0, 0);
                        // A frequency that is its own mirror has no imaginary part in a real signal.
                        if (mirror == bin) (b, d) = (0, 0);
                        (re[mirror], im[mirror]) = (a + d, c - b);
                        (re[bin], im[bin]) = (a - d, b + c);
                    }
                    transform.Inverse(re, im);
                    Unfold(re, output[channel], frame);
                    if (pair) Unfold(im, output[channel + 1], frame);
                }
            }
        });
        return output;

        void Unfold(float[] folded, float[] signal, int frame)
        {
            long start = (long)frame * period - half;
            int from = (int)Math.Max(0, -start), to = (int)Math.Min(2L * period, samples - start);
            for (int i = from; i < to; i++)
            {
                int place = i < period ? i : i - period;
                signal[start + i] += folded[place < half ? place + period - half : place - half] * window[i];
            }
        }
    }

    private static long Work(int frames, int channels, int period) => frames * ((channels + 1) / 2) * FramePartition.TransformWork(period);
}
