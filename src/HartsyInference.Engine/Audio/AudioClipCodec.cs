using HartsyInference.Audio.Io;
using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>Decodes request <see cref="AudioClip"/>s to float PCM and encodes generated waveforms back to WAV. Only RIFF/WAVE is decodable in-engine: the extension shelled out to ffmpeg for compressed containers, which is a host dependency the Engine deliberately does not take, so anything else is refused with a message naming the limit.</summary>
public static class AudioClipCodec
{
    /// <summary>Decodes a clip to mono float PCM in [-1, 1] at <paramref name="targetSampleRate"/>; empty for no input.</summary>
    public static float[] DecodeMono(AudioClip? clip, int targetSampleRate)
    {
        if (clip is null || clip.Data.Length == 0)
        {
            return [];
        }
        WavFile.DecodedAudio decoded = Decode(clip);
        float[] mono = decoded.ToMono();
        return decoded.SampleRate == targetSampleRate ? mono : Resampler.Create(decoded.SampleRate, targetSampleRate).Resample(mono);
    }

    /// <summary>Decodes a clip to a stereo pair at <paramref name="targetSampleRate"/> (mono sources duplicate the single channel), for the models that need true stereo input such as Demucs.</summary>
    public static (float[] Left, float[] Right) DecodeStereo(AudioClip? clip, int targetSampleRate) => DecodeStereo(clip, targetSampleRate, soxrHq: false);

    /// <summary><see cref="DecodeStereo(AudioClip?, int)"/> resampled with the SoXR-HQ stand-in, for a model whose reference loads audio with <c>librosa.load(sr=...)</c>.</summary>
    internal static (float[] Left, float[] Right) DecodeStereoSoxrHq(AudioClip? clip, int targetSampleRate) => DecodeStereo(clip, targetSampleRate, soxrHq: true);

    private static (float[] Left, float[] Right) DecodeStereo(AudioClip? clip, int targetSampleRate, bool soxrHq)
    {
        if (clip is null || clip.Data.Length == 0)
        {
            return ([], []);
        }
        WavFile.DecodedAudio decoded = Decode(clip);
        float[] left = decoded.Channels.Length > 0 ? decoded.Channels[0] : [];
        float[] right = decoded.Channels.Length > 1 ? decoded.Channels[1] : left;
        int sourceRate = decoded.SampleRate;
        if (sourceRate == targetSampleRate)
        {
            return (left, right);
        }
        if (soxrHq && !SincResampler.SupportsSoxrHqStandIn(sourceRate, targetSampleRate))
        {
            Logs.Warning($"[Audio] {sourceRate} Hz to {targetSampleRate} Hz is too large a ratio for the SoXR-HQ stand-in; "
                + "using the polyphase resampler, which is off the reference route.");
            soxrHq = false;
        }
        // A new polyphase resampler per channel: the filter carries per-stream state.
        float[] Resample(float[] channel) => soxrHq
            ? SincResampler.ResampleSoxrHqStandIn(channel, sourceRate, targetSampleRate)
            : Resampler.Create(sourceRate, targetSampleRate).Resample(channel);
        float[] outLeft = Resample(left);
        float[] outRight = ReferenceEquals(left, right) ? outLeft : Resample(right);
        return (outLeft, outRight);
    }

    /// <summary>Decodes a clip at its native rate and channel count, for pass-through paths that must not resample.</summary>
    public static AudioBuffer DecodeNative(AudioClip? clip)
    {
        if (clip is null || clip.Data.Length == 0)
        {
            return AudioBuffer.Empty;
        }
        WavFile.DecodedAudio decoded = Decode(clip);
        return AudioBuffer.FromChannels(decoded.Channels, decoded.SampleRate);
    }

    /// <summary>Encodes a mono (<paramref name="right"/> null) or stereo waveform as a 16-bit PCM WAV container.</summary>
    public static byte[] EncodeWav(float[] left, float[]? right, int sampleRate) => EncodeWav(left, right, sampleRate, WavSampleFormat.Pcm16);

    /// <summary>Encodes a mono (<paramref name="right"/> null) or stereo waveform as a WAV container in <paramref name="format"/>.</summary>
    public static byte[] EncodeWav(float[] left, float[]? right, int sampleRate, WavSampleFormat format)
    {
        ArgumentNullException.ThrowIfNull(left);
        return WavFile.Encode(right is null ? [left] : [left, right], sampleRate, format);
    }

    /// <summary>Encodes a buffer as a 16-bit PCM WAV container, mono when it carries a single channel.</summary>
    public static byte[] EncodeWav(AudioBuffer audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.IsEmpty)
        {
            return EncodeWav([], null, Math.Max(1, audio.SampleRate));
        }
        (float[] left, float[] right) = audio.ToStereo();
        return audio.ChannelCount == 1 ? EncodeWav(left, null, audio.SampleRate) : EncodeWav(left, right, audio.SampleRate);
    }

    /// <summary>The clip's duration in seconds at <paramref name="sampleRate"/>.</summary>
    public static double Seconds(int sampleCount, int sampleRate) => sampleRate <= 0 ? 0d : sampleCount / (double)sampleRate;

    /// <summary>Streaming samples are interleaved. The engine WAV codec takes one array per channel.</summary>
    public static AudioBuffer FromChunk(AudioChunk chunk)
    {
        int count = chunk.Channels;
        float[] samples = chunk.Samples;
        if (count < 1 || samples.Length % count != 0 || chunk.SampleRate <= 0)
        {
            throw new InvalidDataException("Invalid streaming audio format.");
        }
        if (count == 1)
        {
            // The producer can reuse the input array when the stream advances.
            return AudioBuffer.FromChannels([samples.ToArray()], chunk.SampleRate);
        }
        float[][] channels = new float[count][];
        for (int c = 0; c < count; c++)
        {
            channels[c] = new float[samples.Length / count];
            for (int i = 0; i < channels[c].Length; i++)
            {
                channels[c][i] = samples[i * count + c];
            }
        }
        return AudioBuffer.FromChannels(channels, chunk.SampleRate);
    }

    /// <summary>Validate and encode a complete stream with a consistent channel layout.</summary>
    public static byte[] JoinWav(IReadOnlyList<AudioBuffer> chunks)
    {
        if (chunks.Count == 0)
        {
            throw new InvalidDataException("No streaming audio received.");
        }
        AudioBuffer first = chunks[0];
        if (chunks.Any(c => c.IsEmpty || c.SampleRate != first.SampleRate || c.ChannelCount != first.ChannelCount))
        {
            throw new InvalidDataException("Inconsistent streaming audio format.");
        }
        float[][] channels = new float[first.ChannelCount][];
        for (int c = 0; c < channels.Length; c++)
        {
            channels[c] = chunks.SelectMany(chunk => chunk.Channels[c]).ToArray();
        }
        return WavFile.Encode(channels, first.SampleRate, WavSampleFormat.Pcm16);
    }

    /// <summary>Success result for an audio-producing request (TTS / voice-conv / FX / music).</summary>
    private static WavFile.DecodedAudio Decode(AudioClip clip)
    {
        try
        {
            using MemoryStream stream = new MemoryStream(clip.Data, writable: false);
            return WavFile.Read(stream);
        }
        catch (Exception ex)
        {
            Logs.Error($"[Audio] Failed to decode an input clip (format hint '{clip.Format ?? "none"}').", ex);
            throw new HartsyInferenceException($"The Engine decodes RIFF/WAVE PCM audio only (format hint '{clip.Format ?? "none"}'). Convert the clip to WAV before submitting it — the Engine takes no ffmpeg dependency.", ex);
        }
    }
}
