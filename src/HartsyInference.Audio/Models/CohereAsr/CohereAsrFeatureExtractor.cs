using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>Cohere Transcribe's front end: dither, preemphasis, a 512-point STFT of a symmetric Hann window zero-padded at its edges, a power
/// spectrum through a 128-bin Slaney filterbank, <c>log(mel + 2^-24)</c>, and a per-bin standardization over the clip's own frames. The STFT, the
/// window placement and the filterbank are the shared <see cref="MelSpectrogramExtractor"/> with two of its switches turned on; what is left
/// here is the part no other model does (the dither and the clip-wise standardization).
///
/// <para>The dither is deterministic: upstream seeds a <c>torch.Generator</c> with the clip's sample count and adds <c>1e-5 x randn</c>, so a clip's
/// features never depend on what else was in the batch. <see cref="TorchCompatibleNoise"/> draws the same numbers.</para>
///
/// <para>The STFT yields <c>length / 160 + 1</c> frames and upstream masks the last one out of the statistics and the encoder input, so it is
/// not produced at all here.</para></summary>
public sealed class CohereAsrFeatureExtractor
{
    private const float StdFloor = 1e-5f;
    private const float LogGuard = 5.9604645e-8f; // 2^-24

    private readonly CohereAsrConfig _config;
    private readonly MelSpectrogramExtractor _mel;

    /// <summary>Builds the extractor for <paramref name="config"/>.</summary>
    public CohereAsrFeatureExtractor(CohereAsrConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        _config = config;
        _mel = new MelSpectrogramExtractor(new MelSpectrogramExtractor.Config(
            SampleRate: CohereAsrConfig.SampleRate,
            NFft: 512,
            WinLength: 400,
            HopLength: CohereAsrConfig.HopLength,
            NMels: config.MelBins,
            Fmin: 0.0,
            Fmax: 8000.0,
            Norm: MelSpectrogramExtractor.Normalization.None,
            DropLastStftFrame: false,
            LogBase: MelSpectrogramExtractor.LogBase.Natural,
            LogFloor: LogGuard,
            DynamicRangeDb: 0f,
            NormOffset: 0f,
            NormScale: 1f,
            PowerSpectrum: true,
            Center: true,
            CenterWindowInFft: true,
            AdditiveLogFloor: true,
            ExactFftSize: true,
            SymmetricWindow: true,
            ZeroPadEdges: true));
    }

    /// <summary>Spectrogram frames a clip of <paramref name="samples"/> samples yields: <c>samples / 160</c>.</summary>
    public static int FrameCount(int samples) => samples / CohereAsrConfig.HopLength;

    /// <summary>Turns a mono 16 kHz clip into the encoder's input <c>[frames, melBins]</c> (time-major), freshly allocated for the caller.</summary>
    /// <exception cref="ArgumentException">The clip is shorter than two frames, which leaves no variance to standardize by.</exception>
    public Tensor Compute(ReadOnlySpan<float> clip)
    {
        int samples = clip.Length;
        int frames = FrameCount(samples);
        if (frames < 2)
        {
            throw new ArgumentException($"A clip needs at least {2 * CohereAsrConfig.HopLength} samples; got {samples}.", nameof(clip));
        }

        float[] signal = Prepare(clip);
        int allFrames = _mel.OutputFrames(samples);
        float[] logMel = new float[_config.MelBins * allFrames];
        _mel.ComputeZeroPadded(signal, samples, logMel);

        Tensor features = new(new TensorShape(frames, _config.MelBins), DType.F32);
        Span<float> output = features.AsSpan<float>();
        for (int m = 0; m < _config.MelBins; m++)
        {
            ReadOnlySpan<float> row = logMel.AsSpan(m * allFrames, frames);
            double sum = 0;
            for (int t = 0; t < frames; t++)
            {
                sum += row[t];
            }
            double mean = sum / frames;
            double squares = 0;
            for (int t = 0; t < frames; t++)
            {
                double d = row[t] - mean;
                squares += d * d;
            }
            double std = Math.Sqrt(squares / (frames - 1));
            double scale = 1.0 / (std + StdFloor);
            for (int t = 0; t < frames; t++)
            {
                output[t * _config.MelBins + m] = (float)((row[t] - mean) * scale);
            }
        }
        return features;
    }

    /// <summary>The clip with the dither added and the preemphasis filter applied, as upstream orders them.</summary>
    private float[] Prepare(ReadOnlySpan<float> clip)
    {
        float[] dithered = clip.ToArray();
        // torch.randn below 16 elements takes another path the port does not carry; a clip that short is not speech.
        if (_config.Dither > 0 && dithered.Length >= 16)
        {
            float[] noise = new float[dithered.Length];
            new TorchCompatibleNoise.Stream(dithered.Length).Fill(noise);
            for (int i = 0; i < dithered.Length; i++)
            {
                dithered[i] += _config.Dither * noise[i];
            }
        }
        if (_config.Preemphasis == 0f)
        {
            return dithered;
        }
        float[] emphasized = new float[dithered.Length];
        emphasized[0] = dithered[0];
        for (int i = 1; i < dithered.Length; i++)
        {
            emphasized[i] = dithered[i] - _config.Preemphasis * dithered[i - 1];
        }
        return emphasized;
    }
}
