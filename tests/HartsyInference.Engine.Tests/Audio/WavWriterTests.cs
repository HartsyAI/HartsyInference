using System.Security.Cryptography;
using HartsyInference.Audio.Io;
using HartsyInference.Engine.Audio;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>The one WAV writer: 16-bit output is byte-for-byte what the two older writers produced, and 24-bit and float read back.</summary>
public sealed class WavWriterTests
{
    private static readonly float[] Left = [0f, 0.5f, -0.5f, 1f, -1f, 1.5f, -1.5f, 0.12345f, -0.00001f, 0.99999f, -0.99999f, 2.5e-5f];
    private static readonly float[] Right = [0.25f, -0.25f, 1.2f, -1.2f, 0.1f, 0f, 0.7f, -0.7f, 0.33333f, -0.33333f, 0.5f, -0.5f];

    private static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));

    // SHA-256 of what WavFile.WriteMono16 and AudioClipCodec.EncodeWav produced before they shared one writer.
    [Fact]
    public void MonoSixteenBitIsByteIdenticalToTheOldWriter()
    {
        using MemoryStream stream = new();
        WavFile.WriteMono16(stream, Left, 24000);

        Assert.Equal("94D65424B2FA52D591D5EE9D664F8C708C4DFC368C1DFFC7DC45E53DD22B80A4", Hash(stream.ToArray()));
        Assert.Equal("94D65424B2FA52D591D5EE9D664F8C708C4DFC368C1DFFC7DC45E53DD22B80A4", Hash(AudioClipCodec.EncodeWav(Left, null, 24000)));
    }

    [Fact]
    public void StereoSixteenBitIsByteIdenticalToTheOldWriter() =>
        Assert.Equal("BC0DE11FF8A91CD3DFB0E187FF9D99210BAB6363E38A2ED4FA123146B867ABC6", Hash(AudioClipCodec.EncodeWav(Left, Right, 48000)));

    [Fact]
    public void AnEmptyMonoFileIsTheOldFortyFourByteHeader()
    {
        using MemoryStream stream = new();
        WavFile.WriteMono16(stream, [], 8000);

        Assert.Equal("4F8734C5E13AC599E168CF247A51C1DD0758537CE00BF16D7FED1A3D14D07041", Hash(stream.ToArray()));
        Assert.Equal(44, stream.Length);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void TwentyFourBitReadsBackWithinOneStep(int channels)
    {
        float[][] source = [.. Enumerable.Range(0, channels).Select(c => Enumerable.Range(0, 500).Select(i => MathF.Sin((i + c) * 0.07f) * 0.9f).ToArray())];

        WavFile.DecodedAudio back = WavFile.Read(new MemoryStream(WavFile.Encode(source, 44100, WavSampleFormat.Pcm24)));

        Assert.Equal((channels, 44100, 500), (back.Channels.Length, back.SampleRate, back.Length));
        for (int c = 0; c < channels; c++)
        {
            for (int i = 0; i < 500; i++)
                Assert.InRange(MathF.Abs(back.Channels[c][i] - source[c][i]), 0f, 2f / 8388607f);
        }
    }

    [Fact]
    public void TwentyFourBitUsesTheSameRoundingAndClampAsSixteen()
    {
        byte[] wav = WavFile.Encode([[1f, -1f, 2f, -2f, 0f]], 8000, WavSampleFormat.Pcm24);

        int[] values = [.. Enumerable.Range(0, 5).Select(i => (wav[44 + (i * 3)] | (wav[45 + (i * 3)] << 8) | ((sbyte)wav[46 + (i * 3)] << 16)))];
        Assert.Equal([8388607, -8388607, 8388607, -8388608, 0], values);
    }

    [Fact]
    public void FloatKeepsEverySampleIncludingThoseBeyondOneAndWritesTheFactChunk()
    {
        float[] samples = [0.1f, 1.5f, -3f, 1e-9f];
        byte[] wav = WavFile.Encode([samples, [.. samples.Reverse()]], 32000, WavSampleFormat.Float32);

        Assert.Equal(3, BitConverter.ToUInt16(wav, 20));
        Assert.Equal("fact", System.Text.Encoding.ASCII.GetString(wav, 38, 4));
        Assert.Equal(4u, BitConverter.ToUInt32(wav, 46));
        Assert.Equal(58 + (4 * 2 * 4), wav.Length);
        Assert.Equal((uint)(wav.Length - 8), BitConverter.ToUInt32(wav, 4));
        WavFile.DecodedAudio back = WavFile.Read(new MemoryStream(wav));
        Assert.Equal(samples, back.Channels[0]);
        Assert.Equal(samples.Reverse(), back.Channels[1]);
    }

    [Theory]
    [InlineData(WavSampleFormat.Pcm16)]
    [InlineData(WavSampleFormat.Pcm24)]
    public void AnNaNIsSilenceInPcmAndAnInfinityIsTheLimit(WavSampleFormat format)
    {
        WavFile.DecodedAudio back = WavFile.Read(new MemoryStream(WavFile.Encode(
            [[float.NaN, float.PositiveInfinity, float.NegativeInfinity]], 8000, format)));

        Assert.Equal(0f, back.Channels[0][0]);
        Assert.True(back.Channels[0][1] > 0.999f);
        Assert.True(back.Channels[0][2] < -0.999f);
    }

    [Fact]
    public void ASizePastTheRiffLimitIsRefusedByName()
    {
        ArgumentException error = Assert.Throws<ArgumentException>(() => WavFile.FileBytes(2_000_000_000, 2, WavSampleFormat.Float32));

        Assert.Contains("4 GB", error.Message);
        Assert.True(WavFile.FileBytes(1000, 2, WavSampleFormat.Pcm16) == 44 + 4000);
    }

    [Theory]
    [InlineData(1, 3)]
    [InlineData(1, 1)]
    [InlineData(2, 3)]
    [InlineData(3, 5)]
    public void AnOddDataChunkIsFollowedByAPadByteTheRiffSizeCounts(int channels, int frames)
    {
        float[][] source = [.. Enumerable.Range(0, channels).Select(c => Enumerable.Repeat(0.25f * (c + 1), frames).ToArray())];
        int dataBytes = channels * frames * 3;

        byte[] wav = WavFile.Encode(source, 8000, WavSampleFormat.Pcm24);

        Assert.Equal(dataBytes, (int)BitConverter.ToUInt32(wav, 40));
        Assert.Equal(0, wav.Length % 2);
        Assert.Equal(44 + dataBytes + (dataBytes % 2), wav.Length);
        Assert.Equal((uint)(wav.Length - 8), BitConverter.ToUInt32(wav, 4));
        Assert.Equal(wav.Length, WavFile.FileBytes(frames, channels, WavSampleFormat.Pcm24));
        WavFile.DecodedAudio back = WavFile.Read(new MemoryStream(wav));
        Assert.Equal((channels, frames), (back.Channels.Length, back.Length));
    }

    [Fact]
    public void ChannelsOfDifferentLengthsAreCutToTheShortest()
    {
        WavFile.DecodedAudio back = WavFile.Read(new MemoryStream(WavFile.Encode([[0.5f, 0.5f, 0.5f], [0.5f]], 8000, WavSampleFormat.Float32)));

        Assert.Equal(1, back.Length);
    }
}
