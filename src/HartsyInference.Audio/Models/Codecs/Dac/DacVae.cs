using HartsyInference.Audio.Dsp.Loudness;
using HartsyInference.Audio.Models.Codecs;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Codecs.Dac;

/// <summary>DAC with a variational bottleneck in place of the residual quantiser (Meta's DACVAE, and Aratako's Semantic-DACVAE fine-tunes of it): a continuous latent of <see cref="LatentDim"/> values per frame, the encoder and decoder being the ones <see cref="Dac"/> uses.</summary>
/// <remarks>
/// <para>State-dict layout: <c>encoder.block.*</c> exactly as DAC; <c>quantizer.in_proj</c> (1×1 conv, latent → 2 × <see cref="LatentDim"/>, the first half is the mean) and <c>quantizer.out_proj</c> (1×1 conv, <see cref="LatentDim"/> → encoder width); <c>decoder.model.*</c> with the layout the <see cref="DacConfig"/> says (<see cref="DacConfig.DecoderUnitBlockIndices"/>, <see cref="DacConfig.DecoderFinalKeys"/>). Weights are plain <c>weight_g</c>/<c>weight_v</c> pairs.</para>
/// <para><b>Encoding is the mean</b> of the posterior, never a sample: the Irodori-TTS code encodes with <c>deterministic_encode</c>, and a sampled latent would make two encodes of one clip differ. The scale half of <c>in_proj</c> is not loaded.</para>
/// <para><b>Watermark.</b> The checkpoint still holds the decoder's watermark branch (<c>decoder.wm_model.*</c>). Aratako's Semantic-DACVAE card says the model "was fine-tuned without it", and the Irodori loader sets the decoder's <c>alpha</c> to 0, so its decode is Snake, convolution and tanh over the last decoder stage. That published path is what this class runs; the branch's weights, apart from the two layers that are that final Snake and convolution, are not loaded.</para>
/// </remarks>
public sealed unsafe class DacVae
{
    private readonly DacEncoder _encoder;
    private readonly DacDecoder _decoder;
    private Tensor? _inW;
    private Tensor? _inB;
    private Tensor? _outW;
    private Tensor? _outB;

    /// <summary>Creates the codec for <paramref name="config"/>; <see cref="Semantic48kHz32Dim"/> is the one checkpoint known to fit.</summary>
    public DacVae(DacConfig config)
    {
        Config = config;
        _encoder = new DacEncoder(config, "encoder");
        _decoder = new DacDecoder(config, "decoder");
    }

    /// <summary>Configuration this codec was built with.</summary>
    public DacConfig Config { get; }

    /// <summary>Latent values per frame (the bottleneck width, 32 for Semantic-DACVAE-Japanese-32dim).</summary>
    public int LatentDim => Config.CodebookDim;

    /// <summary>Sample rate of the audio the codec reads and writes.</summary>
    public int SampleRate => Config.SampleRate;

    /// <summary>Samples per latent frame (the product of the encoder strides).</summary>
    public int HopLength => Config.SampleRate / Config.FrameRate;

    /// <summary><c>Aratako/Semantic-DACVAE-Japanese-32dim</c>: 48 kHz mono, strides 2·8·10·12 (1920 samples, 25 frames per second), 32 latent values per frame; the checkpoint's own metadata gives these numbers.</summary>
    public static DacConfig Semantic48kHz32Dim => new()
    {
        SampleRate = 48_000,
        EncoderRates = [2, 8, 10, 12],
        DecoderRates = [12, 10, 8, 2],
        CodebookDim = 32,
        TransposeWeightNormDim0 = true,
        DecoderUnitBlockIndices = [4, 5, 8],
        DecoderFinalKeys = new DacDecoderFinalKeys("wm_model.encoder_block.pre.0", "wm_model.encoder_block.pre.1"),
    };

    /// <summary>Takes the weights it needs from <paramref name="w"/> (the checkpoint's state dict, keys as stored).</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w)
    {
        _encoder.LoadWeights(w);

        Tensor inFull = WeightNormFusion.Compose(w, "quantizer.in_proj");
        _inW = inFull.SliceRows(0, LatentDim);     // the mean half; the scale half only matters when sampling
        _inB = WhisperOps.EnsureF32(w["quantizer.in_proj.bias"]).SliceRows(0, LatentDim);
        _outW = WeightNormFusion.Compose(w, "quantizer.out_proj");
        _outB = WhisperOps.EnsureF32(w["quantizer.out_proj.bias"]);

        _decoder.LoadWeights(w);
    }

    /// <summary>The input conditioning of the Irodori-TTS code (<c>DACVAECodec._normalize_loudness</c>) before it encodes a clip: scales <paramref name="pcm"/> in place to
    /// <paramref name="targetLufs"/> (audiotools' <c>normalize</c>: the loudness of the clip, floored at -70, moved to the target), then back down if its peak passes 1 (<c>ensure_max_of_audio</c>).
    /// The meter is <see cref="Bs1770Loudness"/> in the zero-padded tail block layout audiotools uses.</summary>
    public static void NormalizeLoudness(Span<float> pcm, int sampleRate, double targetLufs = -16.0)
    {
        double measured = Math.Max(Bs1770Loudness.Integrated(pcm, sampleRate, zeroPaddedTailBlock: true), -70.0);
        Bs1770Loudness.ApplyGain(pcm, measured, targetLufs);
        float peak = 0f;
        foreach (float v in pcm)
            peak = Math.Max(peak, Math.Abs(v));
        if (peak > 1f)
            for (int i = 0; i < pcm.Length; i++)
                pcm[i] *= 1f / peak;
    }

    /// <summary>The audio length the encoder works on: <paramref name="samples"/> rounded up to a whole number of frames.</summary>
    public int PaddedLength(int samples) => (samples + HopLength - 1) / HopLength * HopLength;

    /// <summary>Encodes mono <paramref name="pcm"/> at <see cref="SampleRate"/> to the posterior mean, laid out <c>[LatentDim, frames]</c> (channel-major, as the model's <c>[B, D, T]</c> with B = 1). A clip that is not a whole number of frames is reflect-padded at the end, as upstream does.</summary>
    public float[] Encode(IBackend backend, ReadOnlySpan<float> pcm, out int frames)
    {
        if (_inW is null) throw new InvalidOperationException("DacVae weights not loaded.");
        if (pcm.Length == 0) throw new ArgumentException("Audio is empty.", nameof(pcm));

        int padded = PaddedLength(pcm.Length);
        frames = padded / HopLength;
        using Tensor input = new(new TensorShape(1, 1, padded), DType.F32);
        Span<float> dst = input.AsSpan<float>();
        pcm.CopyTo(dst);
        ReflectPadTail(dst, pcm.Length);

        using Tensor latent = _encoder.Forward(backend, input, 1, padded);
        int t = (int)latent.Shape[2];
        using Tensor mean = new(new TensorShape(1, LatentDim, t), DType.F32);
        backend.Conv1d(mean, latent, _inW, _inB, stride: 1, padLeft: 0, padRight: 0, dilation: 1, groups: 1);
        return mean.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Decodes a latent laid out <c>[LatentDim, frames]</c> to mono PCM of <c>frames × HopLength</c> samples at <see cref="SampleRate"/>.</summary>
    public float[] Decode(IBackend backend, ReadOnlySpan<float> latent, int frames)
    {
        if (_outW is null) throw new InvalidOperationException("DacVae weights not loaded.");
        if (latent.Length != LatentDim * frames)
            throw new ArgumentException($"Expected {LatentDim} x {frames} latent values, got {latent.Length}.", nameof(latent));

        using Tensor z = new(new TensorShape(1, LatentDim, frames), DType.F32);
        latent.CopyTo(z.AsSpan<float>());
        using Tensor emb = new(new TensorShape(1, Config.LatentDim, frames), DType.F32);
        backend.Conv1d(emb, z, _outW, _outB, stride: 1, padLeft: 0, padRight: 0, dilation: 1, groups: 1);

        using Tensor pcm = _decoder.Forward(backend, emb, 1, frames);
        return pcm.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Fills <c>audio[length..]</c> with the reflection of the signal about its last sample, the way <c>torch.nn.functional.pad(..., "reflect")</c> does; a tail longer than the clip repeats the reflection, which torch refuses, so the caller keeps clips longer than a frame.</summary>
    private static void ReflectPadTail(Span<float> audio, int length)
    {
        int pad = audio.Length - length;
        if (pad == 0) return;
        if (pad >= length)
            throw new ArgumentException($"A clip of {length} samples is too short to pad by reflection to {audio.Length}.");
        for (int i = 0; i < pad; i++) audio[length + i] = audio[length - 2 - i];
    }

    /// <summary>Every weight tensor this codec owns.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _encoder.EnumerateWeights()) yield return t;
        foreach (Tensor? t in new[] { _inW, _inB, _outW, _outB }) if (t is not null) yield return t;
        foreach (Tensor t in _decoder.EnumerateWeights()) yield return t;
    }
}
