using HartsyInference.Audio.Io;
using Xunit;

namespace HartsyInference.Audio.Tests.Io;

/// <summary>Planar WAV encoding shares the stream writer's layout and bounds its allocations to one file and one block.</summary>
public sealed class WavFileEncodeTests
{
    [Theory]
    [InlineData(WavSampleFormat.Pcm16, 2, 1)]
    [InlineData(WavSampleFormat.Pcm24, 3, 3)]
    [InlineData(WavSampleFormat.Float32, 4, 2)]
    public void UnequalChannelsMatchStreamAcrossBlockBoundary(WavSampleFormat format, int width, int channels)
    {
        const int block = 16_384;
        const int frames = block + 1;
        float[][] source = new float[channels][];
        for (int c = 0; c < channels; c++)
        {
            source[c] = new float[frames + channels - c - 1];
            source[c][0] = c - 0.5f;
            source[c][block - 1] = float.NaN;
            source[c][block] = 0.25f * (c + 1);
        }

        using MemoryStream reference = new();
        WavFile.Write(reference, source, 44_100, format);
        byte[] wav = WavFile.Encode(source, 44_100, format);

        Assert.Equal(reference.ToArray(), wav);
        Assert.Equal(WavFile.FileBytes(frames, channels, format), wav.LongLength);
        Assert.Equal(wav.LongLength + block * channels * (sizeof(float) + width), WavFile.EncodePeakBytes(frames, channels, format));
        Assert.Equal(frames, WavFile.Read(new MemoryStream(wav)).Length);
    }

    [Theory]
    [InlineData(WavSampleFormat.Pcm16, 44)]
    [InlineData(WavSampleFormat.Pcm24, 44)]
    [InlineData(WavSampleFormat.Float32, 58)]
    public void EmptyShortestChannelNeedsOnlyAHeader(WavSampleFormat format, int header)
    {
        float[][] source = [[0.5f], []];
        using MemoryStream reference = new();
        WavFile.Write(reference, source, 48_000, format);
        byte[] wav = WavFile.Encode(source, 48_000, format);

        Assert.Equal(reference.ToArray(), wav);
        Assert.Equal(header, wav.Length);
        Assert.Equal(wav.LongLength, WavFile.EncodePeakBytes(0, 2, format));
    }

    [Fact]
    public void SingleOddPcm24SampleUsesOneBlockEntryAndOnePadByte()
    {
        byte[] wav = WavFile.Encode([[0.5f]], 8_000, WavSampleFormat.Pcm24);
        Assert.Equal(48, wav.Length);
        Assert.Equal(0, wav[^1]);
        Assert.Equal(55L, WavFile.EncodePeakBytes(1, 1, WavSampleFormat.Pcm24));
    }

    [Fact]
    public void MissingChannelsAndInvalidSizesFailBeforeAllocation()
    {
        const WavSampleFormat format = WavSampleFormat.Pcm16;
        Assert.Throws<ArgumentNullException>(() => WavFile.Encode(null!, 44_100, format));
        Assert.Throws<ArgumentException>(() => WavFile.Encode([], 44_100, format));
        Assert.Throws<ArgumentNullException>(() => WavFile.Encode([null!], 44_100, format));
        Assert.Throws<ArgumentException>(() => WavFile.EncodePeakBytes(-1, 2, format));
        Assert.Throws<ArgumentException>(() => WavFile.EncodePeakBytes(1, 0, format));
        Assert.Throws<ArgumentException>(() => WavFile.EncodePeakBytes(1, 32_768, format));
        Assert.Throws<ArgumentException>(() => WavFile.FileBytes(long.MaxValue, 2, format));
        Assert.Throws<ArgumentOutOfRangeException>(() => WavFile.EncodePeakBytes(1, 2, (WavSampleFormat)99));
    }

    [Fact]
    public void StreamableRiffCanExceedTheSingleArrayLimit()
    {
        const WavSampleFormat format = WavSampleFormat.Pcm16;
        long frames = (Array.MaxLength - 44L) / 4;
        Assert.True(WavFile.EncodePeakBytes(frames, 2, format) > Array.MaxLength);
        Assert.True(WavFile.FileBytes(frames + 1, 2, format) > Array.MaxLength);
        Assert.Throws<ArgumentException>(() => WavFile.EncodePeakBytes(frames + 1, 2, format));
    }

    [Fact]
    public void EncodingDoesNotAllocateASecondFileBuffer()
    {
        const WavSampleFormat format = WavSampleFormat.Pcm16;
        const int frames = 65_536;
        float[][] source = [new float[frames], new float[frames]];
        _ = WavFile.Encode(source, 44_100, format);

        long before = GC.GetAllocatedBytesForCurrentThread();
        byte[] wav = WavFile.Encode(source, 44_100, format);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        long payload = WavFile.EncodePeakBytes(frames, source.Length, format);
        Assert.InRange(allocated, payload, payload + 4096);
        GC.KeepAlive(wav);
    }
}
