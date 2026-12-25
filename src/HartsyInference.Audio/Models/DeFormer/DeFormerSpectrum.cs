using HartsyInference.Audio.Dsp.Spectral;
using HartsyInference.Audio.Models.Vocoders;

namespace HartsyInference.Audio.Models.DeFormer;

/// <summary>DeFormer's orthonormal rectangular STFT in [left real, left imaginary, right real, right imaginary] planes.</summary>
internal static class DeFormerSpectrum
{
    internal const int SampleRate = 44_100;
    internal const int Segment = 4 * SampleRate;
    internal const int FFT = 4096;
    internal const int Hop = 1024;
    internal const int Bins = FFT / 2 + 1;
    // The first odd hop count strictly beyond the input. Centered analysis adds one frame.
    internal const int Frames = ((Segment / Hop + 1) | 1) + 1;
    internal const int Plane = Frames * Bins;
    private static readonly float[] _rectangle = Enumerable.Repeat(1f, FFT).ToArray();
    private static readonly float _scale = MathF.Sqrt(FFT);

    /// <summary>Zero-pad a stereo segment to the model grid before reflecting both edges.</summary>
    internal static float[] Encode(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        if (left.Length != right.Length || left.Length > Segment)
        {
            throw new ArgumentException("Expected at most one segment with equal length channels.");
        }
        float[] packed = new float[4 * Plane];
        EncodeChannel(left, packed.AsSpan(0, 2 * Plane));
        EncodeChannel(right, packed.AsSpan(2 * Plane));
        return packed;
    }

    /// <summary>Reconstruct one stereo stem, discarding analysis padding.</summary>
    internal static (float[] Left, float[] Right) Decode(ReadOnlySpan<float> packed)
    {
        if (packed.Length != 4 * Plane) throw new ArgumentException("Expected four spectral planes.", nameof(packed));
        return (DecodeChannel(packed[..(2 * Plane)]), DecodeChannel(packed[(2 * Plane)..]));
    }

    private static void EncodeChannel(ReadOnlySpan<float> samples, Span<float> output)
    {
        float[] padded = new float[(Frames - 1) * Hop];
        samples.CopyTo(padded);
        TorchStft.Forward(padded, FFT, Hop, _rectangle, out float[] real, out float[] imag);
        for (int f = 0; f < Bins; f++)
        {
            for (int t = 0; t < Frames; t++)
            {
                int index = f * Frames + t;
                output[index] = real[t * Bins + f] / _scale;
                output[Plane + index] = imag[t * Bins + f] / _scale;
            }
        }
    }

    private static float[] DecodeChannel(ReadOnlySpan<float> input)
    {
        float[] real = new float[Plane];
        float[] imag = new float[Plane];
        for (int t = 0; t < Frames; t++)
        {
            for (int f = 0; f < Bins; f++)
            {
                int index = f * Frames + t;
                real[t * Bins + f] = input[index] * _scale;
                imag[t * Bins + f] = input[Plane + index] * _scale;
            }
        }
        float[] channel = IStft.Apply(real, imag, Frames, FFT, Hop, -1, _rectangle);
        return channel[..Segment];
    }
}
