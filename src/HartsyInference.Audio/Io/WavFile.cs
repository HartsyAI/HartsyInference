using System.Buffers.Binary;

namespace HartsyInference.Audio.Io;

/// <summary>RIFF/WAVE file reader and writer for the subset of PCM formats that audio
/// inference cares about: 8 / 16 / 24 / 32-bit signed PCM and 32-bit float, mono or
/// multi-channel.
///
/// <para>WAV is intentionally the only format we read natively — everything else
/// (MP3 / FLAC / OGG / OPUS) is handled by asking the user to pipe through ffmpeg or
/// convert at upload time. This keeps HartsyInference.Audio pure C# with zero
/// native-decoder dependencies.</para>
///
/// <para>All samples are returned as normalized <see cref="float"/> in [-1, 1] with
/// channels deinterleaved (mono is the typical STT input).</para></summary>
public static class WavFile
{
    /// <summary>Decoded WAV contents: deinterleaved float samples per channel plus the
    /// header sample rate. Use <see cref="ToMono"/> to downmix.</summary>
    public readonly record struct DecodedAudio(float[][] Channels, int SampleRate)
    {
        /// <summary>Number of samples per channel.</summary>
        public int Length => Channels.Length == 0 ? 0 : Channels[0].Length;

        /// <summary>Downmixes to mono by averaging channels. Returns the existing
        /// mono buffer unchanged if already mono.</summary>
        public float[] ToMono()
        {
            if (Channels.Length == 1) return Channels[0];
            int n = Length;
            float[] mono = new float[n];
            float inv = 1f / Channels.Length;
            for (int c = 0; c < Channels.Length; c++)
            {
                float[] src = Channels[c];
                for (int i = 0; i < n; i++) mono[i] += src[i] * inv;
            }
            return mono;
        }
    }

    /// <summary>Reads a WAV's duration from its headers alone, without allocating samples. It is the declared data size, the
    /// length <see cref="Read(Stream)"/> allocates even when the payload is shorter. False for anything the headers cannot
    /// size: not RIFF/WAVE, no <c>fmt </c> or <c>data</c> chunk, or a streaming data size of 0 or 0xFFFFFFFF.</summary>
    public static bool TryReadDurationSeconds(ReadOnlySpan<byte> bytes, out double seconds)
    {
        seconds = 0;
        if (bytes.Length < 12 || !bytes[..4].SequenceEqual("RIFF"u8) || !bytes[8..12].SequenceEqual("WAVE"u8))
        {
            return false;
        }
        WaveFormat? fmt = null;
        int position = 12;
        while (position + 8 <= bytes.Length)
        {
            ReadOnlySpan<byte> id = bytes.Slice(position, 4);
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(bytes[(position + 4)..]);
            int body = position + 8;
            if (id.SequenceEqual("fmt "u8))
            {
                if (size < 16 || body + (long)size > bytes.Length)
                {
                    return false;
                }
                fmt = WaveFormat.Parse(bytes.Slice(body, (int)size));
            }
            else if (id.SequenceEqual("data"u8))
            {
                if (fmt is null || size is 0 or uint.MaxValue)
                {
                    return false;
                }
                int frameBytes = fmt.Value.NumChannels * (fmt.Value.BitsPerSample / 8);
                if (frameBytes <= 0 || fmt.Value.SampleRate <= 0)
                {
                    return false;
                }
                seconds = size / (double)frameBytes / fmt.Value.SampleRate;
                return true;
            }
            long next = body + (long)size + (size & 1);
            if (next > bytes.Length)
            {
                return false;
            }
            position = (int)next;
        }
        return false;
    }

    /// <summary>Reads a WAV file from disk. Throws <see cref="InvalidDataException"/>
    /// if the file is not a recognized PCM/IEEE-float WAV.</summary>
    public static DecodedAudio Read(string path)
    {
        using FileStream fs = File.OpenRead(path);
        return Read(fs);
    }

    /// <summary>Reads WAV from any seekable stream. The stream is consumed up to the
    /// end of the <c>data</c> chunk; any trailing chunks are ignored.</summary>
    public static DecodedAudio Read(Stream stream)
    {
        Span<byte> header = stackalloc byte[12];
        ReadExact(stream, header);
        if (header[0] != 'R' || header[1] != 'I' || header[2] != 'F' || header[3] != 'F')
            throw new InvalidDataException("Not a RIFF file.");
        if (header[8] != 'W' || header[9] != 'A' || header[10] != 'V' || header[11] != 'E')
            throw new InvalidDataException("RIFF file is not WAVE.");

        WaveFormat? fmt = null;
        Span<byte> chunkHdr = stackalloc byte[8];
        // The RIFF spec puts chunks in any order, so walk them until we find the
        // mandatory `fmt ` and `data` chunks (in that order — `data` always trails).
        while (true)
        {
            int got = stream.Read(chunkHdr);
            if (got < 8) throw new InvalidDataException("Unexpected end of file before data chunk.");

            uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(chunkHdr[4..]);
            string chunkId = System.Text.Encoding.ASCII.GetString(chunkHdr[..4]);

            if (chunkId == "fmt ")
            {
                byte[] fmtBytes = new byte[chunkSize];
                ReadExact(stream, fmtBytes);
                fmt = WaveFormat.Parse(fmtBytes);
                // fmt chunks are padded to even length per RIFF; skip the pad byte.
                if ((chunkSize & 1) == 1) stream.ReadByte();
            }
            else if (chunkId == "data")
            {
                if (fmt is null) throw new InvalidDataException("data chunk preceded fmt chunk.");
                return ReadDataChunk(stream, (int)chunkSize, fmt.Value);
            }
            else
            {
                // Skip unrelated chunks (LIST/INFO/junk/cue/etc.)
                if (stream.CanSeek) stream.Seek(chunkSize + (chunkSize & 1), SeekOrigin.Current);
                else { byte[] discard = new byte[chunkSize + (chunkSize & 1)]; ReadExact(stream, discard); }
            }
        }
    }

    private static DecodedAudio ReadDataChunk(Stream s, int dataBytes, WaveFormat fmt)
    {
        int channels = fmt.NumChannels;
        int bytesPerSample = fmt.BitsPerSample / 8;
        int frameBytes = bytesPerSample * channels;
        int frames = dataBytes / frameBytes;

        float[][] channelData = new float[channels][];
        for (int c = 0; c < channels; c++) channelData[c] = new float[frames];

        byte[] buf = new byte[Math.Min(dataBytes, 1 << 16)];
        int frameIdx = 0;
        int bytesLeft = frames * frameBytes;
        while (bytesLeft > 0)
        {
            int want = Math.Min(buf.Length, bytesLeft);
            // Round to a whole number of frames so the converter loop never straddles one.
            want -= want % frameBytes;
            int read = s.Read(buf, 0, want);
            if (read == 0) break;
            bytesLeft -= read;

            int chunkFrames = read / frameBytes;
            ConvertFrames(buf.AsSpan(0, read), channelData, frameIdx, chunkFrames, fmt);
            frameIdx += chunkFrames;
        }

        return new DecodedAudio(channelData, fmt.SampleRate);
    }

    private static void ConvertFrames(ReadOnlySpan<byte> bytes, float[][] outCh, int frameIdx, int frames, WaveFormat fmt)
    {
        int channels = fmt.NumChannels;
        int sb = fmt.BitsPerSample / 8;

        if (fmt.FormatTag == FormatTag.IeeeFloat && fmt.BitsPerSample == 32)
        {
            for (int f = 0; f < frames; f++)
                for (int c = 0; c < channels; c++)
                    outCh[c][frameIdx + f] = BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice((f * channels + c) * sb));
        }
        else if (fmt.FormatTag == FormatTag.Pcm)
        {
            switch (fmt.BitsPerSample)
            {
                case 8:
                    // Per the WAV spec, 8-bit PCM is unsigned (0..255 centered at 128).
                    for (int f = 0; f < frames; f++)
                        for (int c = 0; c < channels; c++)
                            outCh[c][frameIdx + f] = (bytes[(f * channels + c)] - 128) / 128f;
                    break;
                case 16:
                    for (int f = 0; f < frames; f++)
                        for (int c = 0; c < channels; c++)
                            outCh[c][frameIdx + f] = BinaryPrimitives.ReadInt16LittleEndian(bytes.Slice((f * channels + c) * 2)) / 32768f;
                    break;
                case 24:
                    for (int f = 0; f < frames; f++)
                        for (int c = 0; c < channels; c++)
                        {
                            int off = (f * channels + c) * 3;
                            int v = bytes[off] | (bytes[off + 1] << 8) | (bytes[off + 2] << 16);
                            if ((v & 0x800000) != 0) v |= unchecked((int)0xFF000000);
                            outCh[c][frameIdx + f] = v / 8388608f;
                        }
                    break;
                case 32:
                    for (int f = 0; f < frames; f++)
                        for (int c = 0; c < channels; c++)
                            outCh[c][frameIdx + f] = BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice((f * channels + c) * 4)) / 2147483648f;
                    break;
                default:
                    throw new NotSupportedException($"PCM bit depth {fmt.BitsPerSample} not supported.");
            }
        }
        else
        {
            throw new NotSupportedException($"WAV format tag {fmt.FormatTag} not supported.");
        }
    }

    /// <summary>Writes a mono 16-bit PCM WAV file. Used by TTS pipelines that produce
    /// a float[] waveform in [-1, 1].</summary>
    public static void WriteMono16(string path, ReadOnlySpan<float> samples, int sampleRate)
    {
        using FileStream fs = File.Create(path);
        WriteMono16(fs, samples, sampleRate);
    }

    /// <summary>Writes a fixed 44-byte-header mono 16-bit PCM WAV to <paramref name="stream"/>, rounding and clamping each sample from [-1, 1] to <see cref="short"/> range.</summary>
    public static void WriteMono16(Stream stream, ReadOnlySpan<float> samples, int sampleRate)
        => Write(stream, samples, sampleRate, WavSampleFormat.Pcm16);

    /// <summary>Writes a mono WAV in <paramref name="format"/>.</summary>
    public static void Write(Stream stream, ReadOnlySpan<float> samples, int sampleRate, WavSampleFormat format)
    {
        ArgumentNullException.ThrowIfNull(stream);
        WriteHeader(stream, 1, samples.Length, sampleRate, format);
        byte[] buffer = new byte[BufferFrames * BytesPerSample(format)];
        WriteSamples(stream, samples, format, buffer);
        WritePad(stream, samples.Length, format);
    }

    /// <summary>Writes the channels as one interleaved WAV in <paramref name="format"/>. The shortest channel sets the frame count.</summary>
    public static void Write(Stream stream, IReadOnlyList<float[]> channels, int sampleRate, WavSampleFormat format)
    {
        ArgumentNullException.ThrowIfNull(stream);
        WriteChannels(stream, channels, FrameCount(channels), sampleRate, format);
    }

    private static int FrameCount(IReadOnlyList<float[]> channels)
    {
        ArgumentNullException.ThrowIfNull(channels);
        if (channels.Count == 0)
        {
            throw new ArgumentException("A WAV needs at least one channel.", nameof(channels));
        }
        int frames = int.MaxValue;
        foreach (float[] channel in channels)
        {
            ArgumentNullException.ThrowIfNull(channel);
            frames = Math.Min(frames, channel.Length);
        }
        return frames;
    }

    private static void WriteChannels(Stream stream, IReadOnlyList<float[]> channels, int frames, int sampleRate, WavSampleFormat format)
    {
        WriteHeader(stream, channels.Count, frames, sampleRate, format);
        float[] block = new float[BlockSamples(frames, channels.Count)];
        byte[] buffer = new byte[block.Length * BytesPerSample(format)];
        for (int start = 0; start < frames; start += BufferFrames)
        {
            int count = Math.Min(BufferFrames, frames - start);
            for (int c = 0; c < channels.Count; c++)
            {
                float[] channel = channels[c];
                for (int i = 0; i < count; i++)
                {
                    block[i * channels.Count + c] = channel[start + i];
                }
            }
            WriteSamples(stream, block.AsSpan(0, count * channels.Count), format, buffer);
        }
        WritePad(stream, (long)frames * channels.Count, format);
    }

    /// <summary>Encodes the channels as a WAV in <paramref name="format"/> and returns the bytes.</summary>
    public static byte[] Encode(IReadOnlyList<float[]> channels, int sampleRate, WavSampleFormat format)
    {
        int frames = FrameCount(channels);
        byte[] bytes = new byte[EncodedLength(frames, channels.Count, format)];
        using MemoryStream stream = new(bytes, writable: true);
        WriteChannels(stream, channels, frames, sampleRate, format);
        return bytes;
    }

    /// <summary>Payload bytes for the returned WAV and both interleaving buffers, excluding caller-owned channels.</summary>
    internal static long EncodePeakBytes(long frames, int channels, WavSampleFormat format) =>
        EncodedLength(frames, channels, format) + (long)BlockSamples(frames, channels) * (sizeof(float) + BytesPerSample(format));

    private static int BlockSamples(long frames, int channels) => checked((int)Math.Min(frames, BufferFrames) * channels);

    private static int EncodedLength(long frames, int channels, WavSampleFormat format)
    {
        long length = FileBytes(frames, channels, format);
        if (length > Array.MaxLength)
        {
            throw new ArgumentException($"A {length}-byte WAV exceeds the byte array limit. Use the stream writer instead.");
        }
        return (int)length;
    }

    /// <summary>The size of the file <see cref="Write(Stream, ReadOnlySpan{float}, int, WavSampleFormat)"/> produces for this much audio.</summary>
    /// <exception cref="ArgumentException">The channel count, frame count or file size does not fit the WAV format.</exception>
    public static long FileBytes(long frames, int channels, WavSampleFormat format)
    {
        int width = BytesPerSample(format);
        if (channels < 1 || channels > ushort.MaxValue / width)
        {
            throw new ArgumentException($"Invalid WAV block alignment for {channels} channels as {format}.", nameof(channels));
        }
        int header = HeaderBytes(format);
        // The RIFF size excludes eight header bytes and includes even-byte padding.
        long maxData = (uint.MaxValue + 8L - header) & ~1L;
        if (frames < 0 || frames > maxData / (channels * width))
        {
            throw new ArgumentException(
                $"{frames} frames of {channels} channel(s) as {format} do not fit in a WAV: the RIFF container is limited to 4 GB.");
        }
        long data = frames * channels * width;
        return header + data + (data & 1);
    }

    /// <summary>A RIFF chunk with an odd size is followed by one pad byte that the chunk size does not count.</summary>
    private static void WritePad(Stream stream, long samples, WavSampleFormat format)
    {
        if (((samples * BytesPerSample(format)) & 1) == 1)
        {
            stream.WriteByte(0);
        }
    }

    private const int BufferFrames = 1 << 14;

    private static int BytesPerSample(WavSampleFormat format) => format switch
    {
        WavSampleFormat.Pcm16 => 2,
        WavSampleFormat.Pcm24 => 3,
        WavSampleFormat.Float32 => 4,
        _ => throw new ArgumentOutOfRangeException(nameof(format), format, "Unknown WAV sample format."),
    };

    /// <summary>44 bytes for PCM; float adds the two bytes of fmt extension and the fact chunk the spec requires for non-PCM.</summary>
    private static int HeaderBytes(WavSampleFormat format) => format == WavSampleFormat.Float32 ? 58 : 44;

    private static void WriteHeader(Stream stream, int channels, int frames, int sampleRate, WavSampleFormat format)
    {
        long fileBytes = FileBytes(frames, channels, format);
        bool isFloat = format == WavSampleFormat.Float32;
        int bytesPerSample = BytesPerSample(format);
        int dataBytes = frames * channels * bytesPerSample;
        Span<byte> hdr = stackalloc byte[58];
        hdr = hdr[..HeaderBytes(format)];
        "RIFF"u8.CopyTo(hdr);
        BinaryPrimitives.WriteUInt32LittleEndian(hdr[4..], (uint)(fileBytes - 8));
        "WAVE"u8.CopyTo(hdr[8..]);
        "fmt "u8.CopyTo(hdr[12..]);
        BinaryPrimitives.WriteUInt32LittleEndian(hdr[16..], isFloat ? 18u : 16u);
        BinaryPrimitives.WriteUInt16LittleEndian(hdr[20..], isFloat ? (ushort)FormatTag.IeeeFloat : (ushort)FormatTag.Pcm);
        BinaryPrimitives.WriteUInt16LittleEndian(hdr[22..], (ushort)channels);
        BinaryPrimitives.WriteUInt32LittleEndian(hdr[24..], (uint)sampleRate);
        BinaryPrimitives.WriteUInt32LittleEndian(hdr[28..], (uint)(sampleRate * channels * bytesPerSample));
        BinaryPrimitives.WriteUInt16LittleEndian(hdr[32..], (ushort)(channels * bytesPerSample));
        BinaryPrimitives.WriteUInt16LittleEndian(hdr[34..], (ushort)(bytesPerSample * 8));
        int at = 36;
        if (isFloat)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(hdr[36..], 0);   // cbSize
            "fact"u8.CopyTo(hdr[38..]);
            BinaryPrimitives.WriteUInt32LittleEndian(hdr[42..], 4);
            BinaryPrimitives.WriteUInt32LittleEndian(hdr[46..], (uint)frames);
            at = 50;
        }
        "data"u8.CopyTo(hdr[at..]);
        BinaryPrimitives.WriteUInt32LittleEndian(hdr[(at + 4)..], (uint)dataBytes);
        stream.Write(hdr);
    }

    /// <summary>Converts interleaved samples and writes them. A NaN is written as silence in the PCM formats.</summary>
    private static void WriteSamples(Stream stream, ReadOnlySpan<float> samples, WavSampleFormat format, byte[] buffer)
    {
        int width = BytesPerSample(format);
        int perPass = buffer.Length / width;
        for (int i = 0; i < samples.Length; i += perPass)
        {
            int n = Math.Min(perPass, samples.Length - i);
            Span<byte> bytes = buffer;
            for (int k = 0; k < n; k++)
            {
                float v = samples[i + k];
                switch (format)
                {
                    case WavSampleFormat.Pcm16:
                        BinaryPrimitives.WriteInt16LittleEndian(bytes[(k * 2)..], (short)ToPcm(v, 32767f, 32768f));
                        break;
                    case WavSampleFormat.Pcm24:
                        int s24 = ToPcm(v, 8388607f, 8388608f);
                        bytes[k * 3] = (byte)s24;
                        bytes[(k * 3) + 1] = (byte)(s24 >> 8);
                        bytes[(k * 3) + 2] = (byte)(s24 >> 16);
                        break;
                    default:
                        BinaryPrimitives.WriteSingleLittleEndian(bytes[(k * 4)..], v);
                        break;
                }
            }
            stream.Write(buffer, 0, n * width);
        }
    }

    private static int ToPcm(float v, float scale, float negativeLimit)
        => float.IsNaN(v) ? 0 : (int)Math.Clamp(MathF.Round(v * scale), -negativeLimit, scale);

    private static void ReadExact(Stream s, Span<byte> dst)
    {
        int read = 0;
        while (read < dst.Length)
        {
            int got = s.Read(dst[read..]);
            if (got == 0) throw new EndOfStreamException();
            read += got;
        }
    }

    private static void ReadExact(Stream s, byte[] dst) => ReadExact(s, dst.AsSpan());

    private enum FormatTag : ushort { Pcm = 1, IeeeFloat = 3, Extensible = 0xFFFE }

    private readonly record struct WaveFormat(FormatTag FormatTag, int NumChannels, int SampleRate, int BitsPerSample)
    {
        public static WaveFormat Parse(ReadOnlySpan<byte> bytes)
        {
            ushort tag = BinaryPrimitives.ReadUInt16LittleEndian(bytes);
            ushort ch = BinaryPrimitives.ReadUInt16LittleEndian(bytes[2..]);
            uint sr = BinaryPrimitives.ReadUInt32LittleEndian(bytes[4..]);
            ushort bps = BinaryPrimitives.ReadUInt16LittleEndian(bytes[14..]);

            // WAVE_FORMAT_EXTENSIBLE wraps a subformat GUID at offset 24 (cbSize+22).
            // The first 2 bytes of the GUID are the real format tag.
            if (tag == (ushort)FormatTag.Extensible && bytes.Length >= 26)
            {
                tag = BinaryPrimitives.ReadUInt16LittleEndian(bytes[24..]);
            }

            return new WaveFormat((FormatTag)tag, ch, (int)sr, bps);
        }
    }
}
