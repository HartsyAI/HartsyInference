using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Numerics;

namespace HartsyInference.Audio.Dsp.Spectral;

/// <summary>The forward short-time Fourier transform of <c>torch.stft(x, n_fft, hop, win_length=n_fft, window=hann_window(n_fft), center=True, return_complex=True)</c>:
/// a periodic Hann window, the clip extended by <c>n_fft/2</c> samples on both sides by reflection (<c>pad_mode='reflect'</c>, the neighbours of the edge sample mirrored,
/// the edge sample itself not repeated), and <c>1 + len/hop</c> frames of <c>n_fft/2 + 1</c> bins. The inverse is <see cref="HartsyInference.Audio.Models.Vocoders.IStft"/>.
/// <para>The vocoder source in <see cref="NsfVocoderDsp"/> has its own forward transform; its right-edge reflection runs in the opposite order (the sample next to the edge
/// lands at the far end of the padding), which changes the last frame or two of a clip. It is left as it is because the models that use it were checked with it.</para></summary>
public static class TorchStft
{
    /// <summary>Transforms mono <paramref name="x"/>; <paramref name="real"/> and <paramref name="imag"/> come back as <c>[frames, n_fft/2 + 1]</c> row-major.</summary>
    /// <exception cref="ArgumentException">The clip is not longer than <c>n_fft/2</c> (torch's reflect padding needs that), or the sizes are not positive and even.</exception>
    public static int Forward(ReadOnlySpan<float> x, int nFft, int hop, out float[] real, out float[] imag) =>
        Forward(x, nFft, hop, null, out real, out imag);

    /// <summary>Uses a caller-supplied analysis window, or the periodic Hann default.</summary>
    internal static int Forward(ReadOnlySpan<float> x, int nFft, int hop, float[]? analysisWindow, out float[] real, out float[] imag)
    {
        if (nFft <= 0 || nFft % 2 != 0 || hop <= 0) throw new ArgumentException("n_fft must be positive and even and hop positive.");
        int pad = nFft / 2;
        if (x.Length <= pad) throw new ArgumentException($"A clip of {x.Length} samples is too short for reflect padding of {pad}.", nameof(x));

        int paddedLength = x.Length + 2 * pad;
        float[] padded = new float[paddedLength];
        x.CopyTo(padded.AsSpan(pad));
        for (int i = 1; i <= pad; i++)
        {
            padded[pad - i] = x[i];                    // left: x[1], x[2], ... mirrored outwards
            padded[pad + x.Length - 1 + i] = x[x.Length - 1 - i];   // right: x[n-2], x[n-3], ... mirrored outwards
        }

        int frames = 1 + (paddedLength - nFft) / hop;
        int bins = nFft / 2 + 1;
        float[] window = analysisWindow ?? HannWindow.Get(nFft);
        if (window.Length != nFft) throw new ArgumentException("Expected one window coefficient per FFT sample.", nameof(analysisWindow));
        float[] re = new float[(long)frames * bins], im = new float[(long)frames * bins];
        float[] re2 = re, im2 = im;
        CpuParallel.For(frames, (long)frames * nFft * 16, f =>
        {
            float[] frame = new float[nFft];
            int start = f * hop;
            for (int k = 0; k < nFft; k++) frame[k] = padded[start + k] * window[k];
            Fft.RealTransform(frame, re2.AsSpan(f * bins, bins), im2.AsSpan(f * bins, bins), nFft);
        });
        real = re;
        imag = im;
        return frames;
    }
}
